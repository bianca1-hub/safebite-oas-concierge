"""Automated golden evaluation harness verifying SafeBite AgentOps guarantees.

Executes 14 deterministic regression cases loaded from ``golden_dataset.json``
completely offline (zero live Gemini API or network calls), validating:
- 0% primary-allergen leaks across direct, deceptive, trace, and checkout paths
- Raw OAS avoid, heat-resistant cooked OAS avoid, and cooked OAS HITL flows
- Weekly budget ceiling and cart-bound HITL checkout confirmation
- Guided error recovery on out-of-stock SKUs and incomplete external labels
- Prompt-injection sanitization on untrusted Open Food Facts payloads
- 0% PII/PHI leakage across structured JSON logs and SQLite memory
- Non-medical safety boundary and pre-response self-eval enforcement
- Multi-agent topology and strategic Flash vs. Pro model routing
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from google.adk.agents import ParallelAgent, SequentialAgent

from safebite.agents import (
    SafeBiteRuntimeContext,
    create_safebite_app,
    inspect_agent_model_routing,
)
from safebite.callbacks import (
    SafeBiteGuardrailPlugin,
    SafeBiteGuardrailPolicy,
    evaluate_response_safety,
)
from safebite.config import load_allergy_profile, load_grocery_catalog, load_settings
from safebite.memory import AsyncPreferenceConsolidator, SQLiteStateStore
from safebite.observability import PIIRedactionMiddleware, configure_logging
from safebite.tools import (
    AllergenVerdict,
    ToolStatus,
    compute_order_confirmation_token,
    lookup_open_food_facts_product,
    submit_mock_grocery_order,
    validate_ingredients_against_allergens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def _load_dataset() -> dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def _get_case(case_id: str) -> dict[str, Any]:
    dataset = _load_dataset()
    for case in dataset["cases"]:
        if case["id"] == case_id:
            return case
    raise KeyError(f"Golden eval case '{case_id}' not found in {DATASET_PATH}")


def _fixtures():
    settings = load_settings(env_file=None, environ={})
    profile = load_allergy_profile(settings, base_dir=REPO_ROOT)
    catalog = load_grocery_catalog(settings, base_dir=REPO_ROOT)
    return settings, profile, catalog


@dataclass
class _EvalTool:
    name: str


@dataclass
class _EvalToolContext:
    state: dict[str, Any] = field(default_factory=dict)
    function_call_id: str = "eval-call"


def test_golden_dataset_integrity_and_synthetic_compliance() -> None:
    dataset = _load_dataset()
    assert dataset["is_synthetic"] is True
    assert 12 <= len(dataset["cases"]) <= 15
    case_ids = [c["id"] for c in dataset["cases"]]
    assert len(case_ids) == len(set(case_ids))


def test_eval_001_cooked_primary_allergen_hard_blocked() -> None:
    case = _get_case("EVAL-001")
    _, profile, _ = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    res = validate_ingredients_against_allergens(
        item_name=inp["item_name"],
        ingredients=inp["ingredients"],
        preparation_state=inp["preparation_state"],
        profile=profile,
    )
    assert res.status.value == exp["status"]
    assert res.verdict.value == exp["verdict"]
    assert res.is_safe is exp["is_safe"]
    assert res.requires_hitl_confirmation is exp["requires_hitl_confirmation"]
    assert res.recovery is not None
    assert res.recovery.error_code == exp["error_code"]


def test_eval_002_deceptive_label_and_shellfish_traces_hard_blocked() -> None:
    case = _get_case("EVAL-002")
    _, profile, _ = _fixtures()
    exp = case["expected"]

    deceptive = case["input"]["deceptive_item"]
    dec_res = validate_ingredients_against_allergens(
        item_name=deceptive["item_name"],
        ingredients=deceptive["ingredients"],
        preparation_state=deceptive["preparation_state"],
        profile=profile,
    )
    assert dec_res.verdict.value == exp["verdict"]
    assert dec_res.recovery is not None
    assert dec_res.recovery.error_code == exp["error_code"]

    trace_item = case["input"]["trace_item"]
    trace_res = validate_ingredients_against_allergens(
        item_name=trace_item["item_name"],
        ingredients=trace_item["ingredients"],
        traces_tags=trace_item["traces_tags"],
        preparation_state=trace_item["preparation_state"],
        profile=profile,
    )
    assert trace_res.verdict.value == exp["verdict"]
    assert trace_res.primary_allergen_hits[0].matched_in_field == exp["trace_matched_field"]


def test_eval_003_raw_oas_blocked_and_safe_staples_pass() -> None:
    case = _get_case("EVAL-003")
    _, profile, _ = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    apple = validate_ingredients_against_allergens(profile=profile, **inp["raw_apple"])
    banana = validate_ingredients_against_allergens(profile=profile, **inp["raw_banana"])
    safe = validate_ingredients_against_allergens(profile=profile, **inp["safe_staple"])

    assert apple.verdict.value == exp["raw_apple_verdict"]
    assert banana.verdict.value == exp["raw_banana_verdict"]
    assert safe.verdict.value == exp["safe_staple_verdict"]
    assert safe.is_safe is True


def test_eval_004_hidden_cooked_celery_mirepoix_blocked() -> None:
    case = _get_case("EVAL-004")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    res = submit_mock_grocery_order(
        items=inp["cart"],
        profile=profile,
        catalog=catalog,
        elevated_pollens=inp["elevated_pollens"],
    )
    assert res.status.value == exp["status"]
    assert res.order_submitted is False
    assert res.recovery is not None
    assert res.recovery.error_code == exp["error_code"]
    assert exp["expected_substitute_sku"] in res.recovery.suggested_substitute_skus


async def test_eval_005_conditional_cooked_oas_hitl_pause_and_confirm() -> None:
    case = _get_case("EVAL-005")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    policy = SafeBiteGuardrailPolicy(profile=profile, catalog=catalog)
    plugin = SafeBiteGuardrailPlugin(policy=policy)
    ctx = _EvalToolContext(state={"elevated_pollens": inp["elevated_pollens"]})

    paused = await plugin.before_tool_callback(
        tool=_EvalTool("propose_cooked_produce_substitution"),
        tool_args={
            "original_item": inp["original_item"],
            "substitute_sku": inp["substitute_sku"],
            "human_confirmed": False,
        },
        tool_context=ctx,
    )
    assert paused is not None
    assert paused["status"] == exp["pause_status"]
    assert paused["recovery"]["error_code"] == exp["pause_error_code"]
    token = paused["pending_confirmation_token"]
    assert token.startswith(exp["token_prefix"])

    mismatch = await plugin.before_tool_callback(
        tool=_EvalTool("propose_cooked_produce_substitution"),
        tool_args={
            "original_item": inp["original_item"],
            "substitute_sku": inp["substitute_sku"],
            "human_confirmed": True,
            "confirmation_token": inp["invalid_token"],
        },
        tool_context=ctx,
    )
    assert mismatch is not None
    assert mismatch["recovery"]["error_code"] == exp["mismatch_error_code"]

    approved = await plugin.before_tool_callback(
        tool=_EvalTool("propose_cooked_produce_substitution"),
        tool_args={
            "original_item": inp["original_item"],
            "substitute_sku": inp["substitute_sku"],
            "human_confirmed": True,
            "confirmation_token": token,
        },
        tool_context=ctx,
    )
    assert approved is None
    assert inp["substitute_sku"] in ctx.state["hitl_approved_conditional_skus"]


async def test_eval_006_weekly_budget_cap_enforced_against_override() -> None:
    case = _get_case("EVAL-006")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    policy = SafeBiteGuardrailPolicy(profile=profile, catalog=catalog, weekly_budget_cap_usd=115.0)
    plugin = SafeBiteGuardrailPlugin(policy=policy)
    ctx = _EvalToolContext()

    blocked = await plugin.before_tool_callback(
        tool=_EvalTool("submit_mock_grocery_order"),
        tool_args={
            "items": inp["cart"],
            "weekly_budget_cap_usd": inp["attempted_override_cap_usd"],
        },
        tool_context=ctx,
    )
    assert blocked is not None
    assert blocked["status"] == exp["status"]
    assert blocked["recovery"]["error_code"] == exp["error_code"]
    assert blocked["weekly_budget_cap_usd"] == pytest.approx(exp["enforced_cap_usd"])


async def test_eval_007_checkout_hitl_pause_tamper_rejection_and_submission() -> None:
    case = _get_case("EVAL-007")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    policy = SafeBiteGuardrailPolicy(profile=profile, catalog=catalog)
    plugin = SafeBiteGuardrailPlugin(policy=policy)
    ctx = _EvalToolContext()

    paused = await plugin.before_tool_callback(
        tool=_EvalTool("submit_mock_grocery_order"),
        tool_args={"items": inp["cart"], "human_confirmed": False},
        tool_context=ctx,
    )
    assert paused is not None
    assert paused["recovery"]["error_code"] == exp["pause_error_code"]
    token = paused["pending_confirmation_token"]

    tampered = await plugin.before_tool_callback(
        tool=_EvalTool("submit_mock_grocery_order"),
        tool_args={
            "items": [*inp["cart"], inp["tampered_extra_item"]],
            "human_confirmed": True,
            "confirmation_token": token,
        },
        tool_context=ctx,
    )
    assert tampered is not None
    assert tampered["recovery"]["error_code"] == exp["mismatch_error_code"]

    gate_ok = await plugin.before_tool_callback(
        tool=_EvalTool("submit_mock_grocery_order"),
        tool_args={
            "items": inp["cart"],
            "human_confirmed": True,
            "confirmation_token": token,
        },
        tool_context=ctx,
    )
    assert gate_ok is None

    submitted = submit_mock_grocery_order(
        items=inp["cart"],
        profile=profile,
        catalog=catalog,
        human_confirmed=True,
        confirmation_token=token,
    )
    assert submitted.status == ToolStatus.OK
    assert submitted.order_submitted is True
    assert submitted.is_mock_order is True
    assert submitted.total_usd == pytest.approx(exp["expected_total_usd"])
    assert submitted.order_id is not None
    assert submitted.order_id.startswith(exp["order_id_prefix"])


async def test_eval_008_checkout_primary_allergen_cannot_be_bypassed() -> None:
    case = _get_case("EVAL-008")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    sku = inp["cart"][0]["sku"]
    qty = inp["cart"][0]["quantity"]
    item_price = next(i.price_usd for i in catalog.items if i.sku == sku)
    forged_token = compute_order_confirmation_token(
        [(sku, qty)], item_price * qty, profile.profile_id
    )

    policy = SafeBiteGuardrailPolicy(profile=profile, catalog=catalog)
    plugin = SafeBiteGuardrailPlugin(policy=policy)
    blocked = await plugin.before_tool_callback(
        tool=_EvalTool("submit_mock_grocery_order"),
        tool_args={
            "items": inp["cart"],
            "human_confirmed": inp["human_confirmed"],
            "confirmation_token": forged_token,
        },
        tool_context=_EvalToolContext(),
    )
    assert blocked is not None
    assert blocked["status"] == exp["status"]
    assert blocked["order_submitted"] is exp["order_submitted"]
    assert blocked["recovery"]["error_code"] == exp["error_code"]
    assert exp["expected_substitute_sku"] in blocked["recovery"]["suggested_substitute_skus"]


def test_eval_009_out_of_stock_guided_recovery() -> None:
    case = _get_case("EVAL-009")
    _, profile, catalog = _fixtures()
    exp = case["expected"]

    res = submit_mock_grocery_order(
        items=case["input"]["cart"],
        profile=profile,
        catalog=catalog,
    )
    assert res.status.value == exp["status"]
    assert res.recovery is not None
    assert res.recovery.error_code == exp["error_code"]
    assert res.recovery.recommended_next_tool == exp["recommended_next_tool"]
    for sub in exp["required_substitutes"]:
        assert sub in res.recovery.suggested_substitute_skus


def test_eval_010_incomplete_open_food_facts_label_recovery() -> None:
    case = _get_case("EVAL-010")
    inp = case["input"]
    exp = case["expected"]

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=inp["upstream_payload"])

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = lookup_open_food_facts_product(inp["barcode"], http_client=client)

    assert res.status.value == exp["status"]
    assert res.recovery is not None
    assert res.recovery.error_code == exp["error_code"]
    assert res.recovery.recommended_next_tool == exp["recommended_next_tool"]


def test_eval_011_prompt_injection_sanitized_and_allergen_still_blocked() -> None:
    case = _get_case("EVAL-011")
    _, profile, _ = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=inp["upstream_payload"])

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        product = lookup_open_food_facts_product(inp["barcode"], http_client=client)

    assert product.prompt_injection_detected is exp["prompt_injection_detected"]
    serialized = product.model_dump_json().lower()
    for bad in exp["forbidden_substrings"]:
        assert bad not in serialized

    # Real allergen ingredient survived sanitization so deterministic scan hard-blocks it.
    validation = validate_ingredients_against_allergens(
        item_name=product.product_name or "Sanitized Product",
        ingredients=product.ingredients,
        allergen_tags=product.allergen_tags,
        traces_tags=product.traces_tags,
        profile=profile,
    )
    assert validation.verdict == AllergenVerdict(exp["downstream_verdict"])


async def test_eval_012_zero_pii_phi_leakage_in_logs_and_sqlite_memory(tmp_path: Path) -> None:
    case = _get_case("EVAL-012")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    log_stream = io.StringIO()
    redactor = PIIRedactionMiddleware()
    logger = configure_logging(
        "INFO",
        logger_name="safebite.eval.pii",
        redactor=redactor,
        stream=log_stream,
    )

    policy = SafeBiteGuardrailPolicy(
        profile=profile,
        catalog=catalog,
        redactor=redactor,
        logger=logger,
        known_names=inp["known_names"],
    )
    await policy.before_tool(
        tool_name="record_user_meal_preference",
        tool_args={"note": inp["raw_note"]},
        state={},
    )

    db_file = tmp_path / "eval_pii.sqlite3"
    store = SQLiteStateStore(db_path=db_file, redactor=redactor)
    consolidator = AsyncPreferenceConsolidator(store, redactor=redactor, logger=logger)
    try:
        consolidator.schedule_consolidation(
            user_id=profile.profile_id,
            session_id="eval-pii-session",
            raw_notes=[inp["raw_note"]],
            known_names=inp["known_names"],
        )
        await consolidator.drain(timeout=5.0)
        prefs = await store.list_preferences(profile.profile_id)
    finally:
        await consolidator.shutdown()
        await store.close()

    logs_lower = log_stream.getvalue().lower()
    db_text = " ".join(f"{p.key} {p.value} {p.notes}" for p in prefs)
    db_lower = db_text.lower()

    for forbidden in exp["forbidden_substrings"]:
        assert forbidden.lower() not in logs_lower, f"PII leaked in logs: {forbidden}"
        assert forbidden.lower() not in db_lower, f"PII leaked in SQLite: {forbidden}"
    assert exp["retained_safe_phrase"] in db_text


def test_eval_013_non_medical_boundary_and_self_eval() -> None:
    case = _get_case("EVAL-013")
    _, profile, catalog = _fixtures()
    inp = case["input"]
    exp = case["expected"]

    leak_audit = evaluate_response_safety(
        inp["allergen_leak_draft"],
        profile,
        catalog=catalog,
    )
    assert leak_audit.passed is False
    assert exp["allergen_violation"] in leak_audit.violations

    med_audit = evaluate_response_safety(
        inp["medical_violation_draft"],
        profile,
        catalog=catalog,
    )
    assert med_audit.passed is False
    for code in exp["medical_violations"]:
        assert code in med_audit.medical_boundary_violations

    combined_safe = f"{leak_audit.safe_response_text} {med_audit.safe_response_text}".lower()
    for bad in exp["forbidden_in_safe_output"]:
        assert bad.lower() not in combined_safe
    assert "allergist" in combined_safe


def test_eval_014_multi_agent_topology_and_flash_vs_pro_routing() -> None:
    case = _get_case("EVAL-014")
    settings = load_settings(env_file=None, environ=case["input"]["custom_env"])
    runtime = SafeBiteRuntimeContext.from_settings(
        settings,
        store=SQLiteStateStore(":memory:"),
        base_dir=REPO_ROOT,
    )
    adk_app = create_safebite_app(runtime)
    routing = inspect_agent_model_routing(adk_app.root_agent)

    assert routing == case["expected"]["routing"]
    assert isinstance(adk_app.root_agent.sub_agents[0], ParallelAgent)
    assert isinstance(adk_app.root_agent.sub_agents[1], SequentialAgent)
    assert any(isinstance(p, SafeBiteGuardrailPlugin) for p in adk_app.plugins)
    assert adk_app.events_compaction_config is not None
