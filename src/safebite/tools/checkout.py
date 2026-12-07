"""Mock grocery checkout tool with deterministic safety, budget & HITL gates."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections import defaultdict
from typing import Any

from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.schemas import GroceryCatalog, UserAllergyProfile
from safebite.tools.allergens import validate_ingredients_against_allergens
from safebite.tools.catalog import search_safe_grocery_substitutes
from safebite.tools.schemas import (
    AllergenVerdict,
    CartLineItemInput,
    MockOrderInput,
    MockOrderOutput,
    OrderLineSummary,
    RecoveryInstruction,
    ToolStatus,
)

_SILENT_LOGGER = logging.getLogger("safebite.tools._internal_checkout_helper")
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


def compute_order_confirmation_token(
    normalized_items: list[tuple[str, int]],
    total_usd: float,
    profile_id: str,
) -> str:
    """Compute a deterministic HITL confirmation token bound to exact cart contents.

    If any SKU, quantity, total, or profile changes after previewing the order,
    the token changes automatically and checkout pauses again for confirmation.
    """
    canonical = json.dumps(
        {
            "profile_id": profile_id,
            "items": sorted(normalized_items),
            "total_usd": f"{total_usd:.2f}",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12].upper()
    return f"CONFIRM-{digest}"


def _suggest_safe_replacements(
    sku: str,
    profile: UserAllergyProfile,
    catalog: GroceryCatalog,
    elevated_pollens: list[str],
) -> list[str]:
    result = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        target_sku=sku,
        elevated_pollens=elevated_pollens,
        limit=3,
        logger=_SILENT_LOGGER,
        tracer=trace.NoOpTracer(),
    )
    return [c.sku for c in result.substitutes]


def submit_mock_grocery_order(
    items: list[CartLineItemInput | dict[str, Any]],
    profile: UserAllergyProfile | dict[str, Any],
    catalog: GroceryCatalog | dict[str, Any],
    weekly_budget_cap_usd: float | None = None,
    human_confirmed: bool = False,
    confirmation_token: str | None = None,
    approved_conditional_skus: list[str] | None = None,
    elevated_pollens: list[str] | None = None,
    *,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> MockOrderOutput:
    """Validate a mock grocery cart and submit ONLY after explicit human confirmation.

    Enforces deterministic fail-closed gates in strict order (none of gates 1–5
    can be bypassed by setting ``human_confirmed=True``):

    1. Input & SKU existence validation (deduplicates repeated SKUs).
    2. Stock availability check against catalog ``stock_qty``.
    3. Deterministic primary-allergen hard block (0% leak policy) and OAS
       ``avoid`` block via ``validate_ingredients_against_allergens``.
    4. Explicit ``approved_conditional_skus`` approval gate for cooked OAS items
       with ``conditional_hitl`` policy.
    5. Weekly budget cap enforcement (defaults to ``profile.weekly_budget_usd``
       unless overridden by ``weekly_budget_cap_usd``).
    6. Explicit Human-in-the-Loop (HITL) confirmation gate requiring BOTH
       ``human_confirmed=True`` AND the exact cart-bound ``confirmation_token``
       returned on the preview call.

    Args:
        items: Non-empty list of ``{"sku": "SB-XXX-000", "quantity": N}`` entries.
        profile: Validated ``UserAllergyProfile`` (or compatible dict).
        catalog: Validated ``GroceryCatalog`` (or compatible dict).
        weekly_budget_cap_usd: Optional hard spending ceiling in USD (defaults to
            ``profile.weekly_budget_usd``).
        human_confirmed: Must be ``True`` ONLY after the user explicitly approves
            the itemized cart summary.
        confirmation_token: Exact token returned in ``pending_confirmation_token``
            from the unconfirmed preview call.
        approved_conditional_skus: List of cooked OAS SKUs explicitly approved
            by the user after reviewing cross-reactivity warnings.
        elevated_pollens: Currently elevated regional pollen IDs.
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``MockOrderOutput`` representing a blocked cart, HITL confirmation pause
        (with ``pending_confirmation_token``), or submitted mock order receipt.

    Failure Recovery:
        - ``SKU_NOT_FOUND`` / ``ITEM_OUT_OF_STOCK``: Swap flagged SKUs using the
          returned ``suggested_substitute_skus`` or ``search_safe_grocery_substitutes``.
        - ``PRIMARY_ALLERGEN_BLOCKED`` / ``OAS_AVOID_BLOCKED``: Remove blocked SKUs
          immediately and replace with safe substitutes.
        - ``OAS_COOKED_HITL_REQUIRED``: Ask the user to approve or replace each SKU
          listed in ``unapproved_conditional_skus``.
        - ``BUDGET_CAP_EXCEEDED``: Reduce quantities or replace expensive SKUs so
          ``total_usd <= weekly_budget_cap_usd``.
        - ``HUMAN_CONFIRMATION_REQUIRED`` / ``CONFIRMATION_TOKEN_MISMATCH``: Display
          the itemized cart and total to the user; once approved, re-call with
          ``human_confirmed=True`` and ``confirmation_token=pending_confirmation_token``.
    """
    with instrument_tool_call(
        "submit_mock_grocery_order",
        intent="Validate cart safety, stock, budget, and HITL confirmation before mock checkout",
        arguments={
            "item_count": len(items) if isinstance(items, list) else 0,
            "weekly_budget_cap_usd": weekly_budget_cap_usd,
            "human_confirmed": human_confirmed,
            "has_confirmation_token": bool(confirmation_token),
            "approved_conditional_skus": approved_conditional_skus or [],
        },
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            user_profile = _coerce_profile(profile)
            grocery_catalog = _coerce_catalog(catalog)
            validated = MockOrderInput.model_validate(
                {
                    "items": items,
                    "weekly_budget_cap_usd": weekly_budget_cap_usd,
                    "human_confirmed": human_confirmed,
                    "confirmation_token": confirmation_token,
                    "approved_conditional_skus": approved_conditional_skus or [],
                    "elevated_pollens": elevated_pollens or [],
                }
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid order payload"
            output = MockOrderOutput(
                status=ToolStatus.ERROR,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Invalid mock order input: {first_msg}",
                    recommended_next_tool="submit_mock_grocery_order",
                    actionable_steps=[
                        "Provide at least one cart item with valid SKU (SB-XXX-000) and "
                        "quantity >= 1.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        budget_cap = (
            validated.weekly_budget_cap_usd
            if validated.weekly_budget_cap_usd is not None
            else user_profile.weekly_budget_usd
        )
        by_sku = {item.sku: item for item in grocery_catalog.items}

        # Combine duplicate SKUs so quantity checks against stock_qty cannot be bypassed.
        merged_quantities: dict[str, int] = defaultdict(int)
        for line in validated.items:
            merged_quantities[line.sku] += line.quantity

        missing_skus = [sku for sku in merged_quantities if sku not in by_sku]
        if missing_skus:
            output = MockOrderOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                currency=grocery_catalog.currency,
                weekly_budget_cap_usd=budget_cap,
                blocked_skus=missing_skus,
                recovery=RecoveryInstruction(
                    error_code="SKU_NOT_FOUND",
                    summary=f"Unknown catalog SKU(s) in cart: {', '.join(missing_skus)}.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Remove unknown SKU(s) from the cart.",
                        "Search valid in-stock SKUs via search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="SKU_NOT_FOUND")
            return output

        # Gate 2: Stock availability
        out_of_stock_skus: list[str] = []
        suggested_subs: list[str] = []
        for sku, qty in merged_quantities.items():
            item = by_sku[sku]
            if not item.in_stock or qty > item.stock_qty:
                out_of_stock_skus.append(sku)
                for sub in _suggest_safe_replacements(
                    sku, user_profile, grocery_catalog, validated.elevated_pollens
                ):
                    if sub not in suggested_subs:
                        suggested_subs.append(sub)

        if out_of_stock_skus:
            output = MockOrderOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                currency=grocery_catalog.currency,
                weekly_budget_cap_usd=budget_cap,
                blocked_skus=out_of_stock_skus,
                recovery=RecoveryInstruction(
                    error_code="ITEM_OUT_OF_STOCK",
                    summary=(
                        "Requested quantity unavailable or out of stock for SKU(s): "
                        f"{', '.join(out_of_stock_skus)}."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Replace out-of-stock SKU(s) with safe in-stock alternatives from "
                        "suggested_substitute_skus, or lower requested quantity.",
                    ],
                    suggested_substitute_skus=suggested_subs,
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="ITEM_OUT_OF_STOCK",
                summary={"out_of_stock_skus": out_of_stock_skus},
            )
            return output

        # Gate 3 & 4: Deterministic allergen & OAS safety check for every cart item
        approved_conditional_set = set(validated.approved_conditional_skus)
        primary_blocked_skus: list[str] = []
        primary_reasons: list[str] = []
        oas_blocked_skus: list[str] = []
        oas_reasons: list[str] = []
        unapproved_conditional: list[str] = []
        line_summaries: list[OrderLineSummary] = []

        for sku, qty in sorted(merged_quantities.items()):
            item = by_sku[sku]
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
                primary_blocked_skus.append(sku)
                hit_names = ", ".join(sorted({h.display_name for h in check.primary_allergen_hits}))
                primary_reasons.append(f"{sku} ({item.name}: {hit_names})")
            elif check.verdict == AllergenVerdict.BLOCKED_OAS_AVOID:
                oas_blocked_skus.append(sku)
                triggers = ", ".join(
                    sorted({f"{h.food_id}/{h.pollen_trigger}" for h in check.oas_conflicts})
                )
                oas_reasons.append(f"{sku} ({item.name}: {triggers})")
            elif (
                check.verdict == AllergenVerdict.CONDITIONAL_HITL
                and sku not in approved_conditional_set
            ):
                unapproved_conditional.append(sku)

            line_total = round(item.price_usd * qty, 2)
            line_summaries.append(
                OrderLineSummary(
                    sku=sku,
                    name=item.name,
                    quantity=qty,
                    unit_price_usd=item.price_usd,
                    line_total_usd=line_total,
                    preparation_state=item.preparation_state,
                    verdict=check.verdict,
                    conditional_hitl_approved=(
                        check.verdict == AllergenVerdict.CONDITIONAL_HITL
                        and sku in approved_conditional_set
                    ),
                )
            )

        total_usd = round(sum(line.line_total_usd for line in line_summaries), 2)
        remaining_budget = round(budget_cap - total_usd, 2)

        if primary_blocked_skus:
            subs: list[str] = []
            for sku in primary_blocked_skus:
                for sub in _suggest_safe_replacements(
                    sku, user_profile, grocery_catalog, validated.elevated_pollens
                ):
                    if sub not in subs:
                        subs.append(sub)
            output = MockOrderOutput(
                status=ToolStatus.BLOCKED,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                blocked_skus=primary_blocked_skus,
                recovery=RecoveryInstruction(
                    error_code="PRIMARY_ALLERGEN_BLOCKED",
                    summary=(
                        "Checkout HARD-BLOCKED due to primary allergen conflict(s): "
                        + "; ".join(primary_reasons)
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Remove all primary-allergen SKUs immediately (cannot be overridden by "
                        "human_confirmed=True).",
                        "Substitute with safe allergen-free SKUs listed in "
                        "suggested_substitute_skus.",
                    ],
                    suggested_substitute_skus=subs,
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="PRIMARY_ALLERGEN_BLOCKED",
                summary={"blocked_skus": primary_blocked_skus},
            )
            return output

        if oas_blocked_skus:
            subs = []
            for sku in oas_blocked_skus:
                for sub in _suggest_safe_replacements(
                    sku, user_profile, grocery_catalog, validated.elevated_pollens
                ):
                    if sub not in subs:
                        subs.append(sub)
            output = MockOrderOutput(
                status=ToolStatus.BLOCKED,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                blocked_skus=oas_blocked_skus,
                recovery=RecoveryInstruction(
                    error_code="OAS_AVOID_BLOCKED",
                    summary=(
                        "Checkout blocked due to OAS cross-reactivity avoid rule(s): "
                        + "; ".join(oas_reasons)
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Remove the flagged OAS avoid SKU(s) from the cart.",
                        "Replace with safe low-OAS SKUs from suggested_substitute_skus.",
                    ],
                    suggested_substitute_skus=subs,
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="OAS_AVOID_BLOCKED",
                summary={"blocked_skus": oas_blocked_skus},
            )
            return output

        if unapproved_conditional:
            output = MockOrderOutput(
                status=ToolStatus.NEEDS_CONFIRMATION,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                unapproved_conditional_skus=unapproved_conditional,
                recovery=RecoveryInstruction(
                    error_code="OAS_COOKED_HITL_REQUIRED",
                    summary=(
                        "Checkout paused: explicit user confirmation is required for cooked OAS "
                        f"produce SKU(s): {', '.join(unapproved_conditional)}."
                    ),
                    recommended_next_tool="submit_mock_grocery_order",
                    actionable_steps=[
                        "Ask the user to explicitly confirm whether they tolerate each cooked "
                        f"OAS SKU ({', '.join(unapproved_conditional)}).",
                        "If approved, include those SKUs in approved_conditional_skus when "
                        "re-calling submit_mock_grocery_order.",
                        "If declined, replace them via search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="OAS_COOKED_HITL_REQUIRED",
                summary={"unapproved_conditional_skus": unapproved_conditional},
            )
            return output

        # Gate 5: Weekly budget cap enforcement
        if total_usd > budget_cap:
            overage = round(total_usd - budget_cap, 2)
            most_expensive = max(line_summaries, key=lambda line: line.line_total_usd)
            output = MockOrderOutput(
                status=ToolStatus.BLOCKED,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                recovery=RecoveryInstruction(
                    error_code="BUDGET_CAP_EXCEEDED",
                    summary=(
                        f"Cart total ${total_usd:.2f} exceeds weekly budget cap "
                        f"${budget_cap:.2f} by ${overage:.2f}."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        f"Reduce cart spend by at least ${overage:.2f}.",
                        f"Consider reducing quantity or swapping highest-cost item "
                        f"{most_expensive.sku} ({most_expensive.name}, "
                        f"${most_expensive.line_total_usd:.2f}).",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="BUDGET_CAP_EXCEEDED",
                summary={"total_usd": total_usd, "budget_cap": budget_cap, "overage": overage},
            )
            return output

        # Gate 6: Explicit HITL checkout confirmation + cart-bound token check
        expected_token = compute_order_confirmation_token(
            list(merged_quantities.items()),
            total_usd,
            user_profile.profile_id,
        )
        if not validated.human_confirmed or not validated.confirmation_token:
            output = MockOrderOutput(
                status=ToolStatus.NEEDS_CONFIRMATION,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                pending_confirmation_token=expected_token,
                recovery=RecoveryInstruction(
                    error_code="HUMAN_CONFIRMATION_REQUIRED",
                    summary=(
                        f"Explicit human approval required before submitting mock order "
                        f"totaling ${total_usd:.2f} ({len(line_summaries)} unique SKU(s))."
                    ),
                    recommended_next_tool="submit_mock_grocery_order",
                    actionable_steps=[
                        "Present the itemized cart, total, and remaining weekly budget "
                        "to the user.",
                        "Ask for explicit approval to submit the mock order.",
                        "Only after the user approves, re-call submit_mock_grocery_order with "
                        f"human_confirmed=True and confirmation_token='{expected_token}'.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="HUMAN_CONFIRMATION_REQUIRED",
                summary={"total_usd": total_usd, "line_count": len(line_summaries)},
            )
            return output

        if not hmac.compare_digest(validated.confirmation_token.strip(), expected_token):
            output = MockOrderOutput(
                status=ToolStatus.NEEDS_CONFIRMATION,
                currency=grocery_catalog.currency,
                line_items=line_summaries,
                total_usd=total_usd,
                weekly_budget_cap_usd=budget_cap,
                remaining_budget_usd=remaining_budget,
                pending_confirmation_token=expected_token,
                recovery=RecoveryInstruction(
                    error_code="CONFIRMATION_TOKEN_MISMATCH",
                    summary=(
                        "Provided confirmation_token does not match the current cart contents "
                        "or total. Fresh user confirmation is required."
                    ),
                    recommended_next_tool="submit_mock_grocery_order",
                    actionable_steps=[
                        "Display the updated itemized cart summary to the user.",
                        "Obtain fresh confirmation and re-call submit_mock_grocery_order with "
                        f"human_confirmed=True and confirmation_token='{expected_token}'.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="CONFIRMATION_TOKEN_MISMATCH",
                summary={"total_usd": total_usd},
            )
            return output

        order_id = f"MOCK-ORD-{expected_token.removeprefix('CONFIRM-')[:10]}"
        output = MockOrderOutput(
            status=ToolStatus.OK,
            is_mock_order=True,
            order_submitted=True,
            order_id=order_id,
            currency=grocery_catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=budget_cap,
            remaining_budget_usd=remaining_budget,
        )
        outcome.record(
            status=output.status.value,
            summary={
                "order_id": order_id,
                "total_usd": total_usd,
                "line_count": len(line_summaries),
            },
        )
        return output
