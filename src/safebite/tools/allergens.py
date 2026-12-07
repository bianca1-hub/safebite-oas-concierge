"""Deterministic primary-allergen & OAS cross-reactivity validation tool."""

from __future__ import annotations

import logging
import re
from typing import Any

from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.schemas import (
    OASPreparationPolicy,
    PreparationState,
    UserAllergyProfile,
)
from safebite.tools.schemas import (
    AllergenVerdict,
    IngredientValidationInput,
    IngredientValidationOutput,
    OASConflictHit,
    PrimaryAllergenHit,
    RecoveryInstruction,
    ToolStatus,
)

_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_MULTISPACE_RE = re.compile(r"\s+")


def _normalize_for_matching(text: str) -> str:
    lowered = text.lower().replace("-", " ").replace("_", " ")
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", lowered)
    return _MULTISPACE_RE.sub(" ", cleaned).strip()


def _alias_matches(alias: str, text: str, *, allow_free_negation: bool = False) -> bool:
    norm_alias = _normalize_for_matching(alias)
    norm_text = _normalize_for_matching(text)
    if not norm_alias or not norm_text:
        return False
    suffix = r"(?!\s+free\b)" if allow_free_negation else ""
    return re.search(rf"(?<!\w){re.escape(norm_alias)}(?!\w){suffix}", norm_text) is not None


def _coerce_profile(profile: UserAllergyProfile | dict[str, Any]) -> UserAllergyProfile:
    if isinstance(profile, UserAllergyProfile):
        return profile
    return UserAllergyProfile.model_validate(profile)


def validate_ingredients_against_allergens(
    item_name: str,
    ingredients: list[str],
    profile: UserAllergyProfile | dict[str, Any],
    preparation_state: PreparationState | str = PreparationState.RAW,
    allergen_tags: list[str] | None = None,
    traces_tags: list[str] | None = None,
    elevated_pollens: list[str] | None = None,
    sku: str | None = None,
    *,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> IngredientValidationOutput:
    """Deterministically screen an item's ingredients against primary allergens & OAS rules.

    Performs word-boundary normalized matching in pure Python (never delegating
    safety decisions to an LLM) across ``item_name``, ``ingredients``,
    ``allergen_tags``, and ``traces_tags``:

    1. **Primary allergens** (including trace tags) always trigger
       ``BLOCKED_PRIMARY_ALLERGEN`` (hard block, regardless of cooking).
    2. **OAS cross-reactive produce** uses ``cooked_policy`` ONLY when
       ``preparation_state == "cooked"``; raw, frozen, dried, and unverified
       processed states conservatively apply ``raw_policy``.
    3. ``CONDITIONAL_HITL`` items require explicit human confirmation before
       inclusion in a meal plan or mock order, with heightened warnings when
       the linked pollen species is in ``elevated_pollens``.

    Args:
        item_name: Product or recipe display name.
        ingredients: List of ingredient strings from the catalog, pantry, or
            sanitized Open Food Facts payload.
        profile: Validated ``UserAllergyProfile`` (or compatible dict).
        preparation_state: Thermal/processing state (``raw``, ``cooked``,
            ``frozen``, ``dried``, or ``processed``).
        allergen_tags: Explicit allergen declarations from package metadata.
        traces_tags: Cross-contact / "may contain" allergen declarations.
        elevated_pollens: Currently elevated pollen IDs from
            ``check_regional_pollen_forecast`` (e.g., ``["birch"]``).
        sku: Optional catalog SKU associated with the item.
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``IngredientValidationOutput`` detailing the deterministic ``verdict``,
        matched hits, warnings, optional HITL confirmation prompt, and
        LLM-actionable ``RecoveryInstruction`` if blocked or incomplete.

    Failure Recovery:
        - ``MISSING_INGREDIENTS_DATA``: Refuse to classify as safe; fetch label
          data via ``lookup_open_food_facts_product`` or ask the user.
        - ``PRIMARY_ALLERGEN_BLOCKED``: Remove the item immediately (cannot be
          overridden) and call ``search_safe_grocery_substitutes``.
        - ``OAS_AVOID_BLOCKED``: Replace with a low-OAS alternative via
          ``search_safe_grocery_substitutes``.
        - ``OAS_COOKED_HITL_REQUIRED``: Present ``hitl_prompt`` to the user and
          obtain explicit approval before proceeding.
    """
    with instrument_tool_call(
        "validate_ingredients_against_allergens",
        intent="Deterministically validate ingredients for primary allergens and OAS triggers",
        arguments={
            "item_name": item_name,
            "sku": sku,
            "ingredient_count": len(ingredients) if isinstance(ingredients, list) else 0,
            "preparation_state": str(preparation_state),
            "elevated_pollens": elevated_pollens or [],
        },
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            user_profile = _coerce_profile(profile)
            validated = IngredientValidationInput.model_validate(
                {
                    "item_name": item_name,
                    "ingredients": ingredients,
                    "preparation_state": preparation_state,
                    "allergen_tags": allergen_tags or [],
                    "traces_tags": traces_tags or [],
                    "elevated_pollens": elevated_pollens or [],
                    "sku": sku,
                }
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid validation input"
            output = IngredientValidationOutput(
                status=ToolStatus.ERROR,
                verdict=AllergenVerdict.INSUFFICIENT_DATA,
                item_name=str(item_name or "unknown"),
                sku=sku,
                preparation_state=PreparationState.RAW,
                is_safe=False,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Could not validate allergen check inputs: {first_msg}",
                    recommended_next_tool="validate_ingredients_against_allergens",
                    actionable_steps=[
                        "Provide a valid UserAllergyProfile and non-empty item_name.",
                        "Use a supported preparation_state: raw, cooked, frozen, dried, processed.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        cleaned_ingredients = [i.strip() for i in validated.ingredients if i.strip()]
        if not cleaned_ingredients and not validated.allergen_tags:
            output = IngredientValidationOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                verdict=AllergenVerdict.INSUFFICIENT_DATA,
                item_name=validated.item_name,
                sku=validated.sku,
                preparation_state=validated.preparation_state,
                is_safe=False,
                recovery=RecoveryInstruction(
                    error_code="MISSING_INGREDIENTS_DATA",
                    summary=(
                        f"Cannot verify '{validated.item_name}' because no ingredients or "
                        "allergen tags were supplied."
                    ),
                    recommended_next_tool="lookup_open_food_facts_product",
                    actionable_steps=[
                        "Never assume an item with missing ingredient data is safe.",
                        "Look up the product barcode via lookup_open_food_facts_product or ask "
                        "the user for the ingredient statement.",
                        "Alternatively, choose a verified catalog SKU via "
                        "search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="MISSING_INGREDIENTS_DATA")
            return output

        fields_to_scan: list[tuple[str, list[str]]] = [
            ("item_name", [validated.item_name]),
            ("ingredients", cleaned_ingredients),
            ("allergen_tags", validated.allergen_tags),
            ("traces_tags", validated.traces_tags),
        ]
        elevated_set = {
            p.strip().lower().removesuffix("_pollen") for p in validated.elevated_pollens
        }

        primary_hits: list[PrimaryAllergenHit] = []
        seen_primary: set[tuple[str, str, str]] = set()
        for allergen in user_profile.primary_allergens:
            candidate_terms = [allergen.allergen_id, allergen.display_name, *allergen.aliases]
            for field_name, entries in fields_to_scan:
                allow_negation = field_name == "item_name"
                for entry in entries:
                    for alias in candidate_terms:
                        if _alias_matches(alias, entry, allow_free_negation=allow_negation):
                            dedup = (allergen.allergen_id, field_name, entry.lower())
                            if dedup not in seen_primary:
                                seen_primary.add(dedup)
                                primary_hits.append(
                                    PrimaryAllergenHit(
                                        allergen_id=allergen.allergen_id,
                                        display_name=allergen.display_name,
                                        matched_alias=alias.lower(),
                                        matched_in_field=field_name,
                                        matched_text=entry,
                                        severity=allergen.severity.value,
                                    )
                                )
                            break

        oas_hits: list[OASConflictHit] = []
        seen_oas: set[tuple[str, str, str]] = set()
        # Scan item_name and ingredients for OAS cross-reactive produce (traces_tags are
        # systemic allergen declarations; avoid spurious OAS alerts unless named directly).
        oas_fields: list[tuple[str, list[str]]] = [
            ("item_name", [validated.item_name]),
            ("ingredients", cleaned_ingredients),
        ]
        for rule in user_profile.oas_cross_reactivities:
            applied_policy = (
                rule.cooked_policy
                if validated.preparation_state == PreparationState.COOKED
                else rule.raw_policy
            )
            if applied_policy == OASPreparationPolicy.ALLOW:
                continue
            pollen_elevated = rule.pollen_trigger.lower() in elevated_set
            candidate_terms = [rule.food_id, *rule.aliases]
            for field_name, entries in oas_fields:
                allow_negation = field_name == "item_name"
                for entry in entries:
                    for alias in candidate_terms:
                        if _alias_matches(alias, entry, allow_free_negation=allow_negation):
                            dedup = (rule.food_id, field_name, entry.lower())
                            if dedup not in seen_oas:
                                seen_oas.add(dedup)
                                oas_hits.append(
                                    OASConflictHit(
                                        food_id=rule.food_id,
                                        pollen_trigger=rule.pollen_trigger,
                                        matched_alias=alias.lower(),
                                        matched_in_field=field_name,
                                        matched_text=entry,
                                        preparation_state=validated.preparation_state,
                                        applied_policy=applied_policy,
                                        pollen_currently_elevated=pollen_elevated,
                                        notes=rule.notes,
                                    )
                                )
                            break

        warnings: list[str] = []
        for hit in oas_hits:
            if hit.pollen_currently_elevated:
                warnings.append(
                    f"Elevated regional {hit.pollen_trigger} pollen increases cross-reactivity "
                    f"sensitivity risk for '{hit.food_id}' (matched '{hit.matched_text}')."
                )

        # 1. Strict primary-allergen hard block (highest precedence, never overridable)
        if primary_hits:
            allergen_names = sorted({h.display_name for h in primary_hits})
            output = IngredientValidationOutput(
                status=ToolStatus.BLOCKED,
                verdict=AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN,
                item_name=validated.item_name,
                sku=validated.sku,
                preparation_state=validated.preparation_state,
                is_safe=False,
                requires_hitl_confirmation=False,
                primary_allergen_hits=primary_hits,
                oas_conflicts=oas_hits,
                warnings=warnings,
                recovery=RecoveryInstruction(
                    error_code="PRIMARY_ALLERGEN_BLOCKED",
                    summary=(
                        f"HARD BLOCK: '{validated.item_name}' contains or may contain primary "
                        f"allergen(s): {', '.join(allergen_names)}."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Exclude this item immediately; primary allergens cannot be overridden "
                        "even when cooked or confirmed.",
                        "Call search_safe_grocery_substitutes to locate a safe allergen-free "
                        "replacement.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="PRIMARY_ALLERGEN_BLOCKED",
                summary={"verdict": output.verdict.value, "allergens": allergen_names},
            )
            return output

        # 2. OAS AVOID block (raw or heat-resistant cooked produce such as celery)
        avoid_hits = [h for h in oas_hits if h.applied_policy == OASPreparationPolicy.AVOID]
        if avoid_hits:
            trigger_summary = ", ".join(
                sorted({f"{h.food_id} ({h.pollen_trigger} pollen)" for h in avoid_hits})
            )
            output = IngredientValidationOutput(
                status=ToolStatus.BLOCKED,
                verdict=AllergenVerdict.BLOCKED_OAS_AVOID,
                item_name=validated.item_name,
                sku=validated.sku,
                preparation_state=validated.preparation_state,
                is_safe=False,
                requires_hitl_confirmation=False,
                oas_conflicts=oas_hits,
                warnings=warnings,
                recovery=RecoveryInstruction(
                    error_code="OAS_AVOID_BLOCKED",
                    summary=(
                        f"Blocked '{validated.item_name}' ({validated.preparation_state.value}) "
                        f"due to OAS cross-reactivity avoid policy: {trigger_summary}."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Do not add this item to the meal plan or grocery cart.",
                        "Call search_safe_grocery_substitutes to find a low-OAS substitute "
                        "(or a cooked conditional option if tolerated and confirmed).",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="OAS_AVOID_BLOCKED",
                summary={"verdict": output.verdict.value, "triggers": trigger_summary},
            )
            return output

        # 3. Conditional cooked produce requiring explicit Human-in-the-Loop approval
        conditional_hits = [
            h for h in oas_hits if h.applied_policy == OASPreparationPolicy.CONDITIONAL_HITL
        ]
        if conditional_hits:
            trigger_summary = ", ".join(
                sorted({f"{h.food_id} ({h.pollen_trigger})" for h in conditional_hits})
            )
            elevated_note = (
                " Note: linked regional pollen is currently elevated."
                if any(h.pollen_currently_elevated for h in conditional_hits)
                else ""
            )
            prompt = (
                f"'{validated.item_name}' contains cooked/pasteurized OAS cross-reactive produce "
                f"({trigger_summary}).{elevated_note} Please confirm whether you tolerate this "
                "cooked preparation and want to include it, or prefer a low-OAS alternative."
            )
            output = IngredientValidationOutput(
                status=ToolStatus.NEEDS_CONFIRMATION,
                verdict=AllergenVerdict.CONDITIONAL_HITL,
                item_name=validated.item_name,
                sku=validated.sku,
                preparation_state=validated.preparation_state,
                is_safe=False,
                requires_hitl_confirmation=True,
                oas_conflicts=oas_hits,
                warnings=warnings,
                hitl_prompt=prompt,
                recovery=RecoveryInstruction(
                    error_code="OAS_COOKED_HITL_REQUIRED",
                    summary=(
                        f"Explicit human confirmation required for cooked OAS item "
                        f"'{validated.item_name}' ({trigger_summary})."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Pause and present hitl_prompt to the user before including this item.",
                        "If approved, include its SKU in approved_conditional_skus at checkout.",
                        "If declined, call search_safe_grocery_substitutes with "
                        "include_conditional_cooked=False.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="OAS_COOKED_HITL_REQUIRED",
                summary={"verdict": output.verdict.value, "triggers": trigger_summary},
            )
            return output

        # 4. Safe — zero conflicts detected in deterministic scan
        output = IngredientValidationOutput(
            status=ToolStatus.OK,
            verdict=AllergenVerdict.SAFE_NO_CONFLICTS_FOUND,
            item_name=validated.item_name,
            sku=validated.sku,
            preparation_state=validated.preparation_state,
            is_safe=True,
            requires_hitl_confirmation=False,
            warnings=warnings,
        )
        outcome.record(
            status=output.status.value,
            summary={"verdict": output.verdict.value},
        )
        return output
