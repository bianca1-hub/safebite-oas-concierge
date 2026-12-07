"""Safe grocery substitute search tool (`search_safe_grocery_substitutes`)."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.schemas import CatalogItem, GroceryCatalog, UserAllergyProfile
from safebite.tools.allergens import validate_ingredients_against_allergens
from safebite.tools.schemas import (
    AllergenVerdict,
    RecoveryInstruction,
    SafeSubstituteCandidate,
    SubstituteSearchInput,
    SubstituteSearchOutput,
    ToolStatus,
)

_SILENT_LOGGER = logging.getLogger("safebite.tools._internal_allergen_filter")
_SILENT_LOGGER.addHandler(logging.NullHandler())
_SILENT_LOGGER.propagate = False


def _coerce_profile(profile: UserAllergyProfile | dict[str, Any]) -> UserAllergyProfile:
    if isinstance(profile, UserAllergyProfile):
        return profile
    return UserAllergyProfile.model_validate(profile)


def _coerce_catalog(catalog: GroceryCatalog | dict[str, Any]) -> GroceryCatalog:
    if isinstance(catalog, GroceryCatalog):
        return catalog
    return GroceryCatalog.model_validate(catalog)


def _contains_disliked_ingredient(item: CatalogItem, disliked: list[str]) -> bool:
    if not disliked:
        return False
    haystack = " ".join([item.name, *item.ingredients]).lower()
    return any(d.strip().lower() in haystack for d in disliked if d.strip())


def search_safe_grocery_substitutes(
    profile: UserAllergyProfile | dict[str, Any],
    catalog: GroceryCatalog | dict[str, Any],
    target_sku: str | None = None,
    query: str | None = None,
    category: str | None = None,
    max_price_usd: float | None = None,
    include_conditional_cooked: bool = False,
    elevated_pollens: list[str] | None = None,
    limit: int = 5,
    *,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> SubstituteSearchOutput:
    """Find safe, in-stock grocery catalog substitutes filtered deterministically.

    Evaluates every candidate item through ``validate_ingredients_against_allergens``
    so primary allergens and OAS ``avoid`` items are never recommended. Ranks
    zero-conflict curated substitutes ahead of same-category or keyword matches,
    and excludes ``conditional_hitl`` cooked produce unless explicitly enabled.

    Args:
        profile: Validated ``UserAllergyProfile`` (or compatible dict).
        catalog: Validated ``GroceryCatalog`` (or compatible dict).
        target_sku: Optional out-of-stock or blocked SKU being replaced.
        query: Optional keyword query matched against SKU name, category,
            ingredients, and dietary tags.
        category: Optional category filter (e.g., ``"produce"``, ``"protein"``).
            Inferred from ``target_sku`` when omitted and ``query`` is ``None``.
        max_price_usd: Optional per-unit maximum price ceiling in USD.
        include_conditional_cooked: If ``True``, include cooked OAS items
            marked ``conditional_hitl`` (flagged with ``requires_hitl_confirmation=True``).
        elevated_pollens: Currently elevated pollen IDs from
            ``check_regional_pollen_forecast``.
        limit: Maximum number of substitute candidates returned (``1`` to ``20``).
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``SubstituteSearchOutput`` with ranked ``SafeSubstituteCandidate`` items,
        exclusion reason counts, and optional recovery instructions.

    Failure Recovery:
        - ``SKU_NOT_FOUND``: Re-call using ``query`` or ``category`` instead of
          an invalid ``target_sku``.
        - ``NO_SAFE_SUBSTITUTES_FOUND``: Relax ``max_price_usd``, broaden
          ``category``, or retry with ``include_conditional_cooked=True`` to
          present cooked produce options for explicit user confirmation.
    """
    with instrument_tool_call(
        "search_safe_grocery_substitutes",
        intent=(
            "Search in-stock grocery catalog items verified free of primary allergens "
            "and OAS triggers"
        ),
        arguments={
            "target_sku": target_sku,
            "query": query,
            "category": category,
            "max_price_usd": max_price_usd,
            "include_conditional_cooked": include_conditional_cooked,
            "limit": limit,
        },
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            user_profile = _coerce_profile(profile)
            grocery_catalog = _coerce_catalog(catalog)
            validated = SubstituteSearchInput.model_validate(
                {
                    "target_sku": target_sku,
                    "query": query,
                    "category": category,
                    "max_price_usd": max_price_usd,
                    "include_conditional_cooked": include_conditional_cooked,
                    "elevated_pollens": elevated_pollens or [],
                    "limit": limit,
                }
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid search parameters"
            output = SubstituteSearchOutput(
                status=ToolStatus.ERROR,
                target_sku=target_sku,
                query=query,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Invalid substitute search input: {first_msg}",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Ensure target_sku matches SB-XXX-000 format when provided.",
                        "Ensure max_price_usd > 0 and limit is between 1 and 20.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        by_sku = {item.sku: item for item in grocery_catalog.items}
        target_item: CatalogItem | None = None
        curated_skus: list[str] = []

        if validated.target_sku is not None:
            target_item = by_sku.get(validated.target_sku)
            if target_item is None:
                output = SubstituteSearchOutput(
                    status=ToolStatus.RECOVERY_REQUIRED,
                    target_sku=validated.target_sku,
                    query=validated.query,
                    recovery=RecoveryInstruction(
                        error_code="SKU_NOT_FOUND",
                        summary=f"Target SKU '{validated.target_sku}' was not found in catalog.",
                        recommended_next_tool="search_safe_grocery_substitutes",
                        actionable_steps=[
                            "Retry search_safe_grocery_substitutes using a keyword query or "
                            "category (produce, protein, grains, dairy, dairy_alternative, "
                            "pantry, beverages) instead of target_sku.",
                        ],
                    ),
                )
                outcome.record(status=output.status.value, error_code="SKU_NOT_FOUND")
                return output
            curated_skus = list(target_item.substitute_skus)

        effective_category = validated.category.lower() if validated.category else None
        if effective_category is None and target_item is not None and not validated.query:
            effective_category = target_item.category.lower()

        query_tokens = (
            [tok for tok in validated.query.lower().split() if tok]
            if validated.query
            else []
        )

        # Build candidate pool: curated substitutes first, then remaining catalog items.
        ordered_pool: list[CatalogItem] = []
        seen_skus: set[str] = set()
        for sub_sku in curated_skus:
            if sub_sku in by_sku and sub_sku not in seen_skus:
                ordered_pool.append(by_sku[sub_sku])
                seen_skus.add(sub_sku)

        for item in grocery_catalog.items:
            if item.sku == validated.target_sku or item.sku in seen_skus:
                continue
            if effective_category and item.category.lower() != effective_category:
                continue
            if query_tokens:
                searchable = " ".join(
                    [item.name, item.category, *item.ingredients, *item.dietary_tags]
                ).lower()
                if not all(tok in searchable for tok in query_tokens):
                    continue
            ordered_pool.append(item)
            seen_skus.add(item.sku)

        excluded_reasons: Counter[str] = Counter()
        candidates: list[SafeSubstituteCandidate] = []
        curated_set = set(curated_skus)

        for item in ordered_pool:
            if not item.in_stock or item.stock_qty <= 0:
                excluded_reasons["out_of_stock"] += 1
                continue
            if validated.max_price_usd is not None and item.price_usd > validated.max_price_usd:
                excluded_reasons["over_max_price"] += 1
                continue
            if _contains_disliked_ingredient(item, user_profile.disliked_ingredients):
                excluded_reasons["disliked_ingredient"] += 1
                continue

            check = validate_ingredients_against_allergens(
                item_name=item.name,
                ingredients=item.ingredients,
                profile=user_profile,
                preparation_state=item.preparation_state,
                allergen_tags=item.allergen_tags,
                elevated_pollens=validated.elevated_pollens,
                sku=item.sku,
                logger=_SILENT_LOGGER,
                tracer=trace.NoOpTracer(),
            )
            if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
                excluded_reasons["primary_allergen"] += 1
                continue
            if check.verdict == AllergenVerdict.BLOCKED_OAS_AVOID:
                excluded_reasons["oas_avoid"] += 1
                continue
            if check.verdict == AllergenVerdict.CONDITIONAL_HITL:
                if not validated.include_conditional_cooked:
                    excluded_reasons["conditional_cooked_requires_hitl"] += 1
                    continue

            is_curated = item.sku in curated_set
            reason = (
                "Curated safe substitute with zero detected allergen/OAS conflicts."
                if is_curated and check.is_safe
                else (
                    "Curated cooked substitute — requires explicit user HITL confirmation."
                    if is_curated
                    else (
                        "In-stock catalog match with zero detected allergen/OAS conflicts."
                        if check.is_safe
                        else "Cooked OAS catalog match — requires explicit user HITL confirmation."
                    )
                )
            )
            candidates.append(
                SafeSubstituteCandidate(
                    sku=item.sku,
                    name=item.name,
                    category=item.category,
                    unit=item.unit,
                    price_usd=item.price_usd,
                    stock_qty=item.stock_qty,
                    preparation_state=item.preparation_state,
                    verdict=check.verdict,
                    requires_hitl_confirmation=check.requires_hitl_confirmation,
                    is_curated_substitute=is_curated,
                    reason=reason,
                    warnings=check.warnings,
                )
            )

        candidates.sort(
            key=lambda c: (
                c.requires_hitl_confirmation,
                not c.is_curated_substitute,
                c.price_usd,
                c.sku,
            )
        )
        selected = candidates[: validated.limit]
        excluded_dict = dict(excluded_reasons)
        excluded_total = sum(excluded_dict.values())

        if not selected:
            steps = [
                "Broaden the search by omitting category or using fewer query keywords.",
            ]
            if validated.max_price_usd is not None:
                steps.append("Increase or omit max_price_usd to include additional safe SKUs.")
            if (
                not validated.include_conditional_cooked
                and excluded_reasons.get("conditional_cooked_requires_hitl", 0) > 0
            ):
                steps.append(
                    "Retry with include_conditional_cooked=True to surface pasteurized/cooked "
                    "OAS options for explicit user confirmation."
                )
            output = SubstituteSearchOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                target_sku=validated.target_sku,
                query=validated.query,
                substitutes=[],
                excluded_count=excluded_total,
                excluded_reasons=excluded_dict,
                recovery=RecoveryInstruction(
                    error_code="NO_SAFE_SUBSTITUTES_FOUND",
                    summary="No in-stock safe substitutes matched the requested filters.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=steps,
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="NO_SAFE_SUBSTITUTES_FOUND",
                summary={"excluded_count": excluded_total},
            )
            return output

        output = SubstituteSearchOutput(
            status=ToolStatus.OK,
            target_sku=validated.target_sku,
            query=validated.query,
            substitutes=selected,
            excluded_count=excluded_total,
            excluded_reasons=excluded_dict,
        )
        outcome.record(
            status=output.status.value,
            summary={
                "returned_count": len(selected),
                "excluded_count": excluded_total,
            },
        )
        return output
