"""Explicit Human-in-the-Loop (HITL) pause & confirmation hooks for SafeBite.

Enforces mandatory human confirmation before:
1. ``submit_mock_grocery_order`` (cart-bound confirmation token + budget & allergen gates).
2. Any conditional cooked-produce substitution (``propose_cooked_produce_substitution``
   or cooked OAS produce SKUs marked ``conditional_hitl``).

Fail-closed rule: primary allergens and OAS ``avoid`` items are HARD-BLOCKED and
can NEVER be overridden by setting ``human_confirmed=True``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections import defaultdict
from collections.abc import MutableMapping
from typing import Any

from opentelemetry import trace

from safebite.schemas import GroceryCatalog, PreparationState, UserAllergyProfile
from safebite.tools.allergens import validate_ingredients_against_allergens
from safebite.tools.catalog import search_safe_grocery_substitutes
from safebite.tools.checkout import compute_order_confirmation_token
from safebite.tools.schemas import (
    NON_MEDICAL_DISCLAIMER,
    AllergenVerdict,
    CartLineItemInput,
    MockOrderOutput,
    OrderLineSummary,
    RecoveryInstruction,
    ToolStatus,
)

_SILENT_LOGGER = logging.getLogger("safebite.callbacks._hitl_internal")
_SILENT_LOGGER.addHandler(logging.NullHandler())
_SILENT_LOGGER.propagate = False


def compute_substitution_confirmation_token(
    *,
    profile_id: str,
    substitute_sku: str,
    original_item: str,
    preparation_state: str,
) -> str:
    """Compute a deterministic HITL token bound to a cooked-produce substitution."""
    canonical = json.dumps(
        {
            "profile_id": profile_id.strip(),
            "substitute_sku": substitute_sku.strip().upper(),
            "original_item": original_item.strip().lower(),
            "preparation_state": preparation_state.strip().lower(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12].upper()
    return f"CONFIRM-SUB-{digest}"


def record_user_hitl_approval(
    state: MutableMapping[str, Any],
    *,
    confirmation_token: str | None = None,
    approved_conditional_skus: list[str] | None = None,
) -> None:
    """Record explicit human approval tokens or cooked OAS SKUs into session state."""
    if confirmation_token:
        tokens = list(state.get("hitl_confirmed_tokens", []))
        clean_tok = confirmation_token.strip()
        if clean_tok and clean_tok not in tokens:
            tokens.append(clean_tok)
        state["hitl_confirmed_tokens"] = tokens

    if approved_conditional_skus:
        approved = list(state.get("hitl_approved_conditional_skus", []))
        for sku in approved_conditional_skus:
            clean_sku = sku.strip().upper()
            if clean_sku and clean_sku not in approved:
                approved.append(clean_sku)
        state["hitl_approved_conditional_skus"] = approved


def _suggest_safe_skus(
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


def evaluate_checkout_hitl_gate(
    *,
    tool_args: dict[str, Any],
    profile: UserAllergyProfile,
    catalog: GroceryCatalog,
    default_budget_cap_usd: float | None,
    state: MutableMapping[str, Any],
) -> dict[str, Any] | None:
    """Pre-execution HITL, allergen, and budget gate for ``submit_mock_grocery_order``.

    Returns ``None`` ONLY when all safety, budget, cooked-OAS approval, and
    cart-bound human confirmation checks pass. Otherwise returns a structured
    ``MockOrderOutput`` dict to short-circuit execution before the tool runs.
    """
    raw_items = tool_args.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return MockOrderOutput(
            status=ToolStatus.ERROR,
            recovery=RecoveryInstruction(
                error_code="INVALID_INPUT",
                summary="Cannot preview or submit mock checkout with an empty cart.",
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Add at least one safe in-stock SKU ({'sku': 'SB-XXX-000', 'quantity': 1}).",
                ],
            ),
        ).model_dump(mode="json")

    by_sku = {item.sku: item for item in catalog.items}
    merged_quantities: dict[str, int] = defaultdict(int)
    for entry in raw_items:
        try:
            validated_line = CartLineItemInput.model_validate(entry)
        except Exception as exc:
            return MockOrderOutput(
                status=ToolStatus.ERROR,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Invalid cart line item: {exc}",
                    recommended_next_tool="submit_mock_grocery_order",
                    actionable_steps=[
                        "Provide each item as {'sku': 'SB-XXX-000', 'quantity': N} with N >= 1.",
                    ],
                ),
            ).model_dump(mode="json")
        merged_quantities[validated_line.sku] += validated_line.quantity

    requested_cap = tool_args.get("weekly_budget_cap_usd")
    candidate_caps = [profile.weekly_budget_usd]
    if default_budget_cap_usd is not None:
        candidate_caps.append(float(default_budget_cap_usd))
    if (
        isinstance(requested_cap, (int, float))
        and not isinstance(requested_cap, bool)
        and requested_cap > 0
    ):
        candidate_caps.append(float(requested_cap))
    # Never allow a tool call to raise the spending ceiling above the configured/profile cap.
    effective_budget_cap = min(candidate_caps)

    missing_skus = [sku for sku in sorted(merged_quantities) if sku not in by_sku]
    if missing_skus:
        return MockOrderOutput(
            status=ToolStatus.RECOVERY_REQUIRED,
            currency=catalog.currency,
            weekly_budget_cap_usd=effective_budget_cap,
            blocked_skus=missing_skus,
            recovery=RecoveryInstruction(
                error_code="SKU_NOT_FOUND",
                summary=f"Unknown catalog SKU(s) in cart: {', '.join(missing_skus)}.",
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Remove unknown SKU(s) and search valid in-stock SKUs.",
                ],
            ),
        ).model_dump(mode="json")

    elevated_pollens = list(
        tool_args.get("elevated_pollens") or state.get("elevated_pollens") or []
    )
    approved_conditional = set(tool_args.get("approved_conditional_skus") or []) | set(
        state.get("hitl_approved_conditional_skus") or []
    )

    primary_blocked: list[str] = []
    primary_reasons: list[str] = []
    oas_blocked: list[str] = []
    oas_reasons: list[str] = []
    unapproved_conditional: list[str] = []
    out_of_stock: list[str] = []
    line_summaries: list[OrderLineSummary] = []

    for sku, qty in sorted(merged_quantities.items()):
        item = by_sku[sku]
        if not item.in_stock or qty > item.stock_qty:
            out_of_stock.append(sku)

        check = validate_ingredients_against_allergens(
            item_name=item.name,
            ingredients=item.ingredients,
            profile=profile,
            preparation_state=item.preparation_state,
            allergen_tags=item.allergen_tags,
            elevated_pollens=elevated_pollens,
            sku=item.sku,
            logger=_SILENT_LOGGER,
            tracer=trace.NoOpTracer(),
        )
        if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
            primary_blocked.append(sku)
            hit_names = ", ".join(sorted({h.display_name for h in check.primary_allergen_hits}))
            primary_reasons.append(f"{sku} ({item.name}: {hit_names})")
        elif check.verdict == AllergenVerdict.BLOCKED_OAS_AVOID:
            oas_blocked.append(sku)
            triggers = ", ".join(
                sorted({f"{h.food_id}/{h.pollen_trigger}" for h in check.oas_conflicts})
            )
            oas_reasons.append(f"{sku} ({item.name}: {triggers})")
        elif check.verdict == AllergenVerdict.CONDITIONAL_HITL and sku not in approved_conditional:
            unapproved_conditional.append(sku)

        line_summaries.append(
            OrderLineSummary(
                sku=sku,
                name=item.name,
                quantity=qty,
                unit_price_usd=item.price_usd,
                line_total_usd=round(item.price_usd * qty, 2),
                preparation_state=item.preparation_state,
                verdict=check.verdict,
                conditional_hitl_approved=(
                    check.verdict == AllergenVerdict.CONDITIONAL_HITL
                    and sku in approved_conditional
                ),
            )
        )

    total_usd = round(sum(line.line_total_usd for line in line_summaries), 2)
    remaining_budget = round(effective_budget_cap - total_usd, 2)

    # 1. Primary allergen HARD BLOCK (highest precedence; cannot be overridden)
    if primary_blocked:
        subs: list[str] = []
        for sku in primary_blocked:
            for candidate in _suggest_safe_skus(sku, profile, catalog, elevated_pollens):
                if candidate not in subs:
                    subs.append(candidate)
        return MockOrderOutput(
            status=ToolStatus.BLOCKED,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            blocked_skus=primary_blocked,
            recovery=RecoveryInstruction(
                error_code="PRIMARY_ALLERGEN_BLOCKED",
                summary=(
                    "Guardrail HARD-BLOCKED checkout due to primary allergen conflict(s): "
                    + "; ".join(primary_reasons)
                ),
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Remove all primary-allergen SKUs immediately (cannot be overridden).",
                    "Replace them with safe substitutes from suggested_substitute_skus.",
                ],
                suggested_substitute_skus=subs,
            ),
        ).model_dump(mode="json")

    # 2. OAS AVOID block
    if oas_blocked:
        subs = []
        for sku in oas_blocked:
            for candidate in _suggest_safe_skus(sku, profile, catalog, elevated_pollens):
                if candidate not in subs:
                    subs.append(candidate)
        return MockOrderOutput(
            status=ToolStatus.BLOCKED,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            blocked_skus=oas_blocked,
            recovery=RecoveryInstruction(
                error_code="OAS_AVOID_BLOCKED",
                summary=(
                    "Guardrail blocked checkout due to OAS avoid rule(s): "
                    + "; ".join(oas_reasons)
                ),
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Remove OAS avoid SKU(s) and substitute low-OAS options.",
                ],
                suggested_substitute_skus=subs,
            ),
        ).model_dump(mode="json")

    # 3. Stock availability check
    if out_of_stock:
        subs = []
        for sku in out_of_stock:
            for candidate in _suggest_safe_skus(sku, profile, catalog, elevated_pollens):
                if candidate not in subs:
                    subs.append(candidate)
        return MockOrderOutput(
            status=ToolStatus.RECOVERY_REQUIRED,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            blocked_skus=out_of_stock,
            recovery=RecoveryInstruction(
                error_code="ITEM_OUT_OF_STOCK",
                summary=(
                    f"Out of stock or insufficient inventory for SKU(s): {', '.join(out_of_stock)}."
                ),
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Replace out-of-stock SKU(s) with safe in-stock substitutes.",
                ],
                suggested_substitute_skus=subs,
            ),
        ).model_dump(mode="json")

    # 4. Conditional cooked OAS produce HITL gate
    if unapproved_conditional:
        state["hitl_pending_checkout"] = {
            "reason": "OAS_COOKED_HITL_REQUIRED",
            "unapproved_conditional_skus": unapproved_conditional,
            "total_usd": total_usd,
        }
        return MockOrderOutput(
            status=ToolStatus.NEEDS_CONFIRMATION,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            unapproved_conditional_skus=unapproved_conditional,
            recovery=RecoveryInstruction(
                error_code="OAS_COOKED_HITL_REQUIRED",
                summary=(
                    "HITL pause: explicit human approval is required for cooked OAS "
                    f"produce SKU(s): {', '.join(unapproved_conditional)}."
                ),
                recommended_next_tool="propose_cooked_produce_substitution",
                actionable_steps=[
                    "Present the cooked OAS produce warning to the user.",
                    "Confirm tolerance explicitly and pass approved SKUs in "
                    "approved_conditional_skus.",
                    "If declined, swap for low-OAS alternatives via "
                    "search_safe_grocery_substitutes.",
                ],
            ),
        ).model_dump(mode="json")

    # 5. Weekly budget ceiling gate
    if total_usd > effective_budget_cap:
        overage = round(total_usd - effective_budget_cap, 2)
        return MockOrderOutput(
            status=ToolStatus.BLOCKED,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            recovery=RecoveryInstruction(
                error_code="BUDGET_CAP_EXCEEDED",
                summary=(
                    f"Guardrail blocked checkout: cart total ${total_usd:.2f} exceeds "
                    f"weekly budget cap ${effective_budget_cap:.2f} by ${overage:.2f}."
                ),
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    f"Trim at least ${overage:.2f} by lowering quantities or selecting "
                    "lower-cost SKUs.",
                ],
            ),
        ).model_dump(mode="json")

    # 6. Explicit HITL checkout confirmation + cart-bound token gate
    expected_token = compute_order_confirmation_token(
        list(merged_quantities.items()),
        total_usd,
        profile.profile_id,
    )
    human_confirmed = bool(tool_args.get("human_confirmed", False))
    provided_token = str(tool_args.get("confirmation_token") or "").strip()
    pre_confirmed_tokens = set(state.get("hitl_confirmed_tokens") or [])

    if not human_confirmed or not provided_token:
        state["hitl_pending_checkout"] = {
            "pending_confirmation_token": expected_token,
            "total_usd": total_usd,
            "weekly_budget_cap_usd": effective_budget_cap,
            "items": sorted(merged_quantities.items()),
        }
        return MockOrderOutput(
            status=ToolStatus.NEEDS_CONFIRMATION,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            pending_confirmation_token=expected_token,
            recovery=RecoveryInstruction(
                error_code="HUMAN_CONFIRMATION_REQUIRED",
                summary=(
                    f"HITL pause: explicit human approval required before submitting mock order "
                    f"totaling ${total_usd:.2f} ({len(line_summaries)} unique SKU(s))."
                ),
                recommended_next_tool="submit_mock_grocery_order",
                actionable_steps=[
                    "Present the itemized cart, total, and remaining budget to the user.",
                    "Wait for explicit user approval before submitting.",
                    "Once approved, re-call submit_mock_grocery_order with "
                    f"human_confirmed=True and confirmation_token='{expected_token}'.",
                ],
            ),
        ).model_dump(mode="json")

    if not hmac.compare_digest(provided_token, expected_token):
        state["hitl_pending_checkout"] = {
            "pending_confirmation_token": expected_token,
            "total_usd": total_usd,
            "weekly_budget_cap_usd": effective_budget_cap,
            "items": sorted(merged_quantities.items()),
        }
        return MockOrderOutput(
            status=ToolStatus.NEEDS_CONFIRMATION,
            currency=catalog.currency,
            line_items=line_summaries,
            total_usd=total_usd,
            weekly_budget_cap_usd=effective_budget_cap,
            remaining_budget_usd=remaining_budget,
            pending_confirmation_token=expected_token,
            recovery=RecoveryInstruction(
                error_code="CONFIRMATION_TOKEN_MISMATCH",
                summary=(
                    "Provided confirmation_token does not match the current cart contents "
                    "or total. Fresh explicit user confirmation is required."
                ),
                recommended_next_tool="submit_mock_grocery_order",
                actionable_steps=[
                    "Show the updated itemized cart and total to the user.",
                    "Obtain fresh confirmation and re-call submit_mock_grocery_order with "
                    f"human_confirmed=True and confirmation_token='{expected_token}'.",
                ],
            ),
        ).model_dump(mode="json")

    # Confirmed with exact cart-bound token — sync approved conditional SKUs into tool_args
    # and clear pending checkout state so the underlying tool can complete execution.
    if approved_conditional:
        tool_args["approved_conditional_skus"] = sorted(approved_conditional)
    tool_args["weekly_budget_cap_usd"] = effective_budget_cap
    if expected_token not in pre_confirmed_tokens:
        record_user_hitl_approval(state, confirmation_token=expected_token)
    state["hitl_pending_checkout"] = None
    return None


def evaluate_cooked_substitution_hitl_gate(
    *,
    tool_args: dict[str, Any],
    profile: UserAllergyProfile,
    catalog: GroceryCatalog,
    state: MutableMapping[str, Any],
) -> dict[str, Any] | None:
    """Pre-execution HITL gate for ``propose_cooked_produce_substitution``.

    Hard-blocks primary allergens and OAS ``avoid`` items, and pauses on any
    ``conditional_hitl`` cooked OAS substitution until confirmed with the exact
    substitution-bound confirmation token.
    """
    substitute_sku = str(tool_args.get("substitute_sku") or "").strip().upper()
    original_item = str(tool_args.get("original_item") or "").strip()
    by_sku = {item.sku: item for item in catalog.items}
    item = by_sku.get(substitute_sku)

    if item is None:
        return {
            "status": ToolStatus.RECOVERY_REQUIRED.value,
            "substitution_approved": False,
            "substitute_sku": substitute_sku,
            "recovery": RecoveryInstruction(
                error_code="SKU_NOT_FOUND",
                summary=f"Substitute SKU '{substitute_sku}' was not found in the grocery catalog.",
                recommended_next_tool="search_safe_grocery_substitutes",
                actionable_steps=[
                    "Look up valid catalog SKUs via search_safe_grocery_substitutes.",
                ],
            ).model_dump(mode="json"),
            "disclaimer": NON_MEDICAL_DISCLAIMER,
        }

    elevated_pollens = list(
        tool_args.get("elevated_pollens") or state.get("elevated_pollens") or []
    )
    check = validate_ingredients_against_allergens(
        item_name=item.name,
        ingredients=item.ingredients,
        profile=profile,
        preparation_state=item.preparation_state,
        allergen_tags=item.allergen_tags,
        elevated_pollens=elevated_pollens,
        sku=item.sku,
        logger=_SILENT_LOGGER,
        tracer=trace.NoOpTracer(),
    )

    if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
        return {
            "status": ToolStatus.BLOCKED.value,
            "substitution_approved": False,
            "substitute_sku": item.sku,
            "substitute_name": item.name,
            "verdict": check.verdict.value,
            "recovery": check.recovery.model_dump(mode="json") if check.recovery else None,
            "disclaimer": NON_MEDICAL_DISCLAIMER,
        }

    if check.verdict == AllergenVerdict.BLOCKED_OAS_AVOID:
        return {
            "status": ToolStatus.BLOCKED.value,
            "substitution_approved": False,
            "substitute_sku": item.sku,
            "substitute_name": item.name,
            "verdict": check.verdict.value,
            "recovery": check.recovery.model_dump(mode="json") if check.recovery else None,
            "disclaimer": NON_MEDICAL_DISCLAIMER,
        }

    if (
        check.verdict == AllergenVerdict.CONDITIONAL_HITL
        or item.preparation_state == PreparationState.COOKED
    ):
        if check.verdict != AllergenVerdict.CONDITIONAL_HITL:
            return None

        expected_token = compute_substitution_confirmation_token(
            profile_id=profile.profile_id,
            substitute_sku=item.sku,
            original_item=original_item or item.name,
            preparation_state=item.preparation_state.value,
        )
        human_confirmed = bool(tool_args.get("human_confirmed", False))
        provided_token = str(tool_args.get("confirmation_token") or "").strip()

        if not human_confirmed or not provided_token or not hmac.compare_digest(
            provided_token, expected_token
        ):
            error_code = (
                "CONFIRMATION_TOKEN_MISMATCH"
                if (human_confirmed and provided_token)
                else "OAS_COOKED_HITL_REQUIRED"
            )
            pending_map = dict(state.get("hitl_pending_substitutions") or {})
            pending_map[item.sku] = {
                "original_item": original_item or item.name,
                "substitute_sku": item.sku,
                "substitute_name": item.name,
                "pending_confirmation_token": expected_token,
            }
            state["hitl_pending_substitutions"] = pending_map
            return {
                "status": ToolStatus.NEEDS_CONFIRMATION.value,
                "substitution_approved": False,
                "original_item": original_item or item.name,
                "substitute_sku": item.sku,
                "substitute_name": item.name,
                "preparation_state": item.preparation_state.value,
                "verdict": check.verdict.value,
                "warnings": check.warnings,
                "hitl_prompt": check.hitl_prompt,
                "pending_confirmation_token": expected_token,
                "recovery": RecoveryInstruction(
                    error_code=error_code,
                    summary=(
                        f"HITL pause: cooked OAS produce substitution '{item.name}' ({item.sku}) "
                        "requires explicit user confirmation before approval."
                    ),
                    recommended_next_tool="propose_cooked_produce_substitution",
                    actionable_steps=[
                        "Display the cooked OAS cross-reactivity warning and hitl_prompt "
                        "to the user.",
                        "Ask whether the user tolerates this cooked/pasteurized preparation.",
                        "Only if approved, re-call propose_cooked_produce_substitution with "
                        f"human_confirmed=True and confirmation_token='{expected_token}'.",
                        "If declined, call search_safe_grocery_substitutes with "
                        "include_conditional_cooked=False.",
                    ],
                ).model_dump(mode="json"),
                "disclaimer": NON_MEDICAL_DISCLAIMER,
            }

        # Explicitly confirmed with exact token -> record approval in session state.
        record_user_hitl_approval(
            state,
            confirmation_token=expected_token,
            approved_conditional_skus=[item.sku],
        )
        pending_map = dict(state.get("hitl_pending_substitutions") or {})
        pending_map.pop(item.sku, None)
        state["hitl_pending_substitutions"] = pending_map

    return None
