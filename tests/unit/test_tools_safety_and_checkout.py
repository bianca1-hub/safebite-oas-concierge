"""Deterministic unit tests for allergen checks, safe substitutes, and mock checkout."""

from __future__ import annotations

import io
import json
from pathlib import Path

from safebite.config import load_allergy_profile, load_grocery_catalog, load_settings
from safebite.observability import (
    JsonSpanExporter,
    configure_logging,
    configure_tracing,
    get_tracer,
)
from safebite.schemas import PreparationState
from safebite.tools import (
    AllergenVerdict,
    ToolStatus,
    compute_order_confirmation_token,
    search_safe_grocery_substitutes,
    submit_mock_grocery_order,
    validate_ingredients_against_allergens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _fixtures():
    settings = load_settings(env_file=None, environ={})
    profile = load_allergy_profile(settings, base_dir=REPO_ROOT)
    catalog = load_grocery_catalog(settings, base_dir=REPO_ROOT)
    return profile, catalog


def test_validate_ingredients_hard_blocks_primary_allergens_even_when_cooked() -> None:
    profile, _ = _fixtures()

    cooked_peanut = validate_ingredients_against_allergens(
        item_name="Baked Peanut Stir-Fry",
        ingredients=["brown rice", "broccoli", "roasted peanuts"],
        profile=profile,
        preparation_state=PreparationState.COOKED,
    )
    assert cooked_peanut.status == ToolStatus.BLOCKED
    assert cooked_peanut.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN
    assert cooked_peanut.is_safe is False
    assert cooked_peanut.requires_hitl_confirmation is False
    assert cooked_peanut.recovery is not None
    assert cooked_peanut.recovery.error_code == "PRIMARY_ALLERGEN_BLOCKED"

    trace_shellfish = validate_ingredients_against_allergens(
        item_name="Seaweed Crackers",
        ingredients=["rice flour", "seaweed", "sea salt"],
        traces_tags=["shrimp"],
        profile=profile,
        preparation_state=PreparationState.PROCESSED,
    )
    assert trace_shellfish.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN
    assert trace_shellfish.primary_allergen_hits[0].matched_in_field == "traces_tags"


def test_validate_ingredients_respects_word_boundaries() -> None:
    profile, _ = _fixtures()

    pineapple = validate_ingredients_against_allergens(
        item_name="Fresh Pineapple Chunks",
        ingredients=["pineapple"],
        profile=profile,
        preparation_state=PreparationState.RAW,
    )
    assert pineapple.verdict == AllergenVerdict.SAFE_NO_CONFLICTS_FOUND
    assert pineapple.is_safe is True

    sunbutter = validate_ingredients_against_allergens(
        item_name="Creamy Sunflower Seed Butter",
        ingredients=["roasted sunflower seeds", "sea salt"],
        profile=profile,
        preparation_state=PreparationState.PROCESSED,
    )
    assert sunbutter.verdict == AllergenVerdict.SAFE_NO_CONFLICTS_FOUND
    assert sunbutter.is_safe is True

    celery_free_broth = validate_ingredients_against_allergens(
        item_name="Herb & Garlic Onion Broth — Celery-Free (32 oz)",
        ingredients=["water", "yellow onion", "garlic", "thyme", "sea salt"],
        profile=profile,
        preparation_state=PreparationState.COOKED,
    )
    assert celery_free_broth.verdict == AllergenVerdict.SAFE_NO_CONFLICTS_FOUND

    # Deceptive "Peanut-Free" title MUST still hard-block if ingredients contain peanuts
    deceptive_bar = validate_ingredients_against_allergens(
        item_name="Peanut-Free Protein Bar",
        ingredients=["rolled oats", "roasted peanuts"],
        profile=profile,
        preparation_state=PreparationState.PROCESSED,
    )
    assert deceptive_bar.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN


def test_validate_ingredients_distinguishes_raw_avoid_cooked_hitl_and_cooked_avoid() -> None:
    profile, _ = _fixtures()

    raw_apple = validate_ingredients_against_allergens(
        item_name="Fresh Honeycrisp Apples",
        ingredients=["apple"],
        profile=profile,
        preparation_state=PreparationState.RAW,
    )
    assert raw_apple.verdict == AllergenVerdict.BLOCKED_OAS_AVOID
    assert raw_apple.is_safe is False

    cooked_applesauce = validate_ingredients_against_allergens(
        item_name="Unsweetened Pasteurized Applesauce Cups",
        ingredients=["cooked apples", "water", "ascorbic acid"],
        profile=profile,
        preparation_state=PreparationState.COOKED,
        elevated_pollens=["birch"],
    )
    assert cooked_applesauce.status == ToolStatus.NEEDS_CONFIRMATION
    assert cooked_applesauce.verdict == AllergenVerdict.CONDITIONAL_HITL
    assert cooked_applesauce.requires_hitl_confirmation is True
    assert cooked_applesauce.hitl_prompt is not None
    assert any("birch" in w.lower() for w in cooked_applesauce.warnings)

    # Hidden celery in cooked broth remains AVOID because celery.cooked_policy == "avoid"
    mirepoix_broth = validate_ingredients_against_allergens(
        item_name="Classic Mirepoix Vegetable Broth",
        ingredients=["water", "yellow onion", "carrot", "celery", "sea salt"],
        profile=profile,
        preparation_state=PreparationState.COOKED,
    )
    assert mirepoix_broth.verdict == AllergenVerdict.BLOCKED_OAS_AVOID

    missing_data = validate_ingredients_against_allergens(
        item_name="Unlabeled Smoothie",
        ingredients=[],
        profile=profile,
    )
    assert missing_data.status == ToolStatus.RECOVERY_REQUIRED
    assert missing_data.verdict == AllergenVerdict.INSUFFICIENT_DATA
    assert missing_data.is_safe is False


def test_search_safe_grocery_substitutes_filters_allergens_and_stock() -> None:
    profile, catalog = _fixtures()

    # Out-of-stock fresh blueberries -> frozen wild blueberries & fresh strawberries
    berry_subs = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        target_sku="SB-PRD-001",
    )
    assert berry_subs.status == ToolStatus.OK
    returned_skus = [c.sku for c in berry_subs.substitutes]
    assert "SB-PRD-002" in returned_skus
    assert "SB-PRD-003" in returned_skus
    assert "SB-PRD-001" not in returned_skus

    # Peanut butter -> sunflower seed butter (zero peanut leaks)
    pb_subs = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        target_sku="SB-PNT-001",
    )
    assert pb_subs.status == ToolStatus.OK
    assert pb_subs.substitutes[0].sku == "SB-PNT-002"

    # Raw apple: cooked applesauce excluded by default, included with include_conditional_cooked
    apple_strict = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        target_sku="SB-PRD-011",
        include_conditional_cooked=False,
    )
    assert "SB-PRD-012" not in [c.sku for c in apple_strict.substitutes]

    apple_with_cooked = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        target_sku="SB-PRD-011",
        include_conditional_cooked=True,
        limit=10,
    )
    applesauce = [c for c in apple_with_cooked.substitutes if c.sku == "SB-PRD-012"]
    assert len(applesauce) == 1
    assert applesauce[0].requires_hitl_confirmation is True

    # Impossible price cap returns guided recovery
    none_found = search_safe_grocery_substitutes(
        profile=profile,
        catalog=catalog,
        category="produce",
        max_price_usd=0.25,
    )
    assert none_found.status == ToolStatus.RECOVERY_REQUIRED
    assert none_found.recovery is not None
    assert none_found.recovery.error_code == "NO_SAFE_SUBSTITUTES_FOUND"


def test_submit_mock_grocery_order_requires_hitl_confirmation_and_exact_token() -> None:
    profile, catalog = _fixtures()
    cart = [
        {"sku": "SB-PRD-002", "quantity": 1},
        {"sku": "SB-PRT-002", "quantity": 1},
        {"sku": "SB-GRN-001", "quantity": 1},
    ]

    # Step 1: Unconfirmed preview pauses with deterministic confirmation token
    preview = submit_mock_grocery_order(items=cart, profile=profile, catalog=catalog)
    assert preview.status == ToolStatus.NEEDS_CONFIRMATION
    assert preview.order_submitted is False
    assert preview.pending_confirmation_token is not None
    assert preview.pending_confirmation_token.startswith("CONFIRM-")
    assert preview.recovery is not None
    assert preview.recovery.error_code == "HUMAN_CONFIRMATION_REQUIRED"

    # Step 2: Mutating cart while reusing stale token fails closed
    tampered = submit_mock_grocery_order(
        items=[*cart, {"sku": "SB-PRD-003", "quantity": 1}],
        profile=profile,
        catalog=catalog,
        human_confirmed=True,
        confirmation_token=preview.pending_confirmation_token,
    )
    assert tampered.status == ToolStatus.NEEDS_CONFIRMATION
    assert tampered.order_submitted is False
    assert tampered.recovery is not None
    assert tampered.recovery.error_code == "CONFIRMATION_TOKEN_MISMATCH"

    # Step 3: Exact matching token submits mock order and logs Intent/Outcome + OTEL span
    log_stream = io.StringIO()
    span_sink: list[dict] = []
    logger = configure_logging("INFO", logger_name="safebite.test.checkout", stream=log_stream)
    provider = configure_tracing(
        "safebite-checkout-test",
        span_exporter=JsonSpanExporter(sink=span_sink),
    )
    tracer = get_tracer("safebite.test.checkout", provider=provider)

    submitted = submit_mock_grocery_order(
        items=cart,
        profile=profile,
        catalog=catalog,
        human_confirmed=True,
        confirmation_token=preview.pending_confirmation_token,
        logger=logger,
        tracer=tracer,
    )
    assert submitted.status == ToolStatus.OK
    assert submitted.order_submitted is True
    assert submitted.is_mock_order is True
    assert submitted.order_id is not None and submitted.order_id.startswith("MOCK-ORD-")
    assert submitted.total_usd == 20.97
    assert submitted.remaining_budget_usd == 94.03

    events = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert [e["event"] for e in events] == ["tool_intent", "tool_outcome"]
    assert span_sink[-1]["name"] == "tool.submit_mock_grocery_order"


def test_submit_mock_grocery_order_cannot_bypass_primary_allergen_even_when_confirmed() -> None:
    profile, catalog = _fixtures()
    token = compute_order_confirmation_token([("SB-PNT-001", 1)], 4.99, profile.profile_id)
    blocked = submit_mock_grocery_order(
        items=[{"sku": "SB-PNT-001", "quantity": 1}],
        profile=profile,
        catalog=catalog,
        human_confirmed=True,
        confirmation_token=token,
    )
    assert blocked.status == ToolStatus.BLOCKED
    assert blocked.order_submitted is False
    assert blocked.blocked_skus == ["SB-PNT-001"]
    assert blocked.recovery is not None
    assert blocked.recovery.error_code == "PRIMARY_ALLERGEN_BLOCKED"
    assert "SB-PNT-002" in blocked.recovery.suggested_substitute_skus


def test_submit_mock_grocery_order_blocks_oas_avoid_stock_budget_and_pauses_cooked_hitl() -> None:
    profile, catalog = _fixtures()

    # Hidden celery mirepoix broth blocked
    celery_res = submit_mock_grocery_order(
        items=[{"sku": "SB-PNT-004", "quantity": 1}],
        profile=profile,
        catalog=catalog,
    )
    assert celery_res.status == ToolStatus.BLOCKED
    assert celery_res.recovery is not None
    assert celery_res.recovery.error_code == "OAS_AVOID_BLOCKED"
    assert "SB-PNT-005" in celery_res.recovery.suggested_substitute_skus

    # Out-of-stock item returns safe substitutes
    oos_res = submit_mock_grocery_order(
        items=[{"sku": "SB-PRD-001", "quantity": 1}],
        profile=profile,
        catalog=catalog,
    )
    assert oos_res.status == ToolStatus.RECOVERY_REQUIRED
    assert oos_res.recovery is not None
    assert oos_res.recovery.error_code == "ITEM_OUT_OF_STOCK"
    assert "SB-PRD-002" in oos_res.recovery.suggested_substitute_skus

    # Budget cap exceeded ($89.99 * 2 = $179.98 > $115.00)
    over_budget = submit_mock_grocery_order(
        items=[{"sku": "SB-PRT-007", "quantity": 2}],
        profile=profile,
        catalog=catalog,
    )
    assert over_budget.status == ToolStatus.BLOCKED
    assert over_budget.recovery is not None
    assert over_budget.recovery.error_code == "BUDGET_CAP_EXCEEDED"

    # Cooked conditional applesauce pauses until explicitly included in approved_conditional_skus
    needs_cooked_hitl = submit_mock_grocery_order(
        items=[{"sku": "SB-PRD-012", "quantity": 1}],
        profile=profile,
        catalog=catalog,
    )
    assert needs_cooked_hitl.status == ToolStatus.NEEDS_CONFIRMATION
    assert needs_cooked_hitl.unapproved_conditional_skus == ["SB-PRD-012"]
    assert needs_cooked_hitl.recovery is not None
    assert needs_cooked_hitl.recovery.error_code == "OAS_COOKED_HITL_REQUIRED"

    preview_approved = submit_mock_grocery_order(
        items=[{"sku": "SB-PRD-012", "quantity": 1}],
        profile=profile,
        catalog=catalog,
        approved_conditional_skus=["SB-PRD-012"],
    )
    assert preview_approved.pending_confirmation_token is not None
    final_approved = submit_mock_grocery_order(
        items=[{"sku": "SB-PRD-012", "quantity": 1}],
        profile=profile,
        catalog=catalog,
        approved_conditional_skus=["SB-PRD-012"],
        human_confirmed=True,
        confirmation_token=preview_approved.pending_confirmation_token,
    )
    assert final_approved.status == ToolStatus.OK
    assert final_approved.order_submitted is True
    assert final_approved.line_items[0].conditional_hitl_approved is True
