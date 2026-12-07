"""Deterministic offline tests for multi-agent ADK orchestration, routing, and Runner flow."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.tools import FunctionTool
from google.genai import types as genai_types

from safebite.agent import app as default_app
from safebite.agent import root_agent as default_root_agent
from safebite.agents import (
    SafeBiteRuntimeContext,
    build_agent_tools,
    create_safebite_app,
    create_safebite_root_agent,
    inspect_agent_model_routing,
)
from safebite.callbacks import SafeBiteGuardrailPlugin
from safebite.config import load_settings
from safebite.memory import (
    PersistentADKSessionService,
    SafeBiteEventsSummarizer,
    SQLiteStateStore,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ScriptedOfflineLlm(BaseLlm):
    """Deterministic offline ``BaseLlm`` stub for zero-network ADK ``Runner`` tests."""

    responses: list[LlmResponse]
    calls: int = 0

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r".*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        yield self.responses[idx]


def test_standard_adk_root_agent_and_app_exports_and_topology() -> None:
    import safebite

    assert isinstance(default_app, App)
    assert default_app.name == "safebite"
    assert default_app.root_agent is default_root_agent
    assert safebite.app is default_app
    assert safebite.root_agent is default_root_agent

    # Verify ADK App plugins, compaction, and resumability are wired cleanly.
    assert any(isinstance(p, SafeBiteGuardrailPlugin) for p in default_app.plugins)
    assert default_app.events_compaction_config is not None
    assert isinstance(default_app.events_compaction_config.summarizer, SafeBiteEventsSummarizer)
    assert default_app.resumability_config is not None
    assert default_app.resumability_config.is_resumable is True

    # Verify multi-agent graph hierarchy:
    # Coordinator -> [ParallelAgent(PollenRisk, PantryCatalog), SequentialAgent(Planner, Verifier)]
    assert isinstance(default_root_agent, LlmAgent)
    assert default_root_agent.name == "safebite_coordinator"
    assert len(default_root_agent.sub_agents) == 2

    parallel_agent, sequential_agent = default_root_agent.sub_agents
    assert isinstance(parallel_agent, ParallelAgent)
    assert parallel_agent.name == "context_gathering_parallel_agent"
    assert [a.name for a in parallel_agent.sub_agents] == [
        "pollen_risk_agent",
        "pantry_catalog_agent",
    ]
    assert [a.output_key for a in parallel_agent.sub_agents] == [
        "pollen_risk_summary",
        "pantry_catalog_summary",
    ]

    assert isinstance(sequential_agent, SequentialAgent)
    assert sequential_agent.name == "meal_planning_verification_pipeline"
    assert [a.name for a in sequential_agent.sub_agents] == [
        "meal_planner_agent",
        "safety_verifier_agent",
    ]
    assert [a.output_key for a in sequential_agent.sub_agents] == [
        "draft_meal_plan",
        "verified_meal_plan",
    ]


def test_strategic_flash_vs_pro_model_routing_follows_env_config() -> None:
    default_routing = inspect_agent_model_routing(default_root_agent)
    assert default_routing == {
        "safebite_coordinator": "gemini-2.5-flash",
        "pollen_risk_agent": "gemini-2.5-flash",
        "pantry_catalog_agent": "gemini-2.5-flash",
        "meal_planner_agent": "gemini-2.5-pro",
        "safety_verifier_agent": "gemini-2.5-flash",
    }

    custom_settings = load_settings(
        env_file=None,
        environ={
            "FAST_MODEL": "gemini-2.5-flash-lite",
            "PLANNER_MODEL": "gemini-2.5-pro-exp",
        },
    )
    runtime = SafeBiteRuntimeContext.from_settings(
        custom_settings,
        store=SQLiteStateStore(":memory:"),
        base_dir=REPO_ROOT,
    )
    custom_root = create_safebite_root_agent(runtime)
    custom_routing = inspect_agent_model_routing(custom_root)
    assert custom_routing == {
        "safebite_coordinator": "gemini-2.5-flash-lite",
        "pollen_risk_agent": "gemini-2.5-flash-lite",
        "pantry_catalog_agent": "gemini-2.5-flash-lite",
        "meal_planner_agent": "gemini-2.5-pro-exp",
        "safety_verifier_agent": "gemini-2.5-flash-lite",
    }


def test_constitutional_prompts_and_adk_tool_declarations_are_valid() -> None:
    runtime = SafeBiteRuntimeContext.from_settings(
        load_settings(env_file=None, environ={}),
        store=SQLiteStateStore(":memory:"),
        base_dir=REPO_ROOT,
    )
    root = create_safebite_root_agent(runtime)

    # Walk all LlmAgents to verify constitutional safety rules and zero persona-name PII.
    llm_agents: list[LlmAgent] = []

    def _collect(agent: Any) -> None:
        if isinstance(agent, LlmAgent):
            llm_agents.append(agent)
        for child in getattr(agent, "sub_agents", []) or []:
            _collect(child)

    _collect(root)
    assert len(llm_agents) == 5

    for agent in llm_agents:
        inst = str(agent.instruction)
        assert "NEVER diagnose allergies" in inst
        assert "validate_ingredients_against_allergens" in inst
        assert "submit_mock_grocery_order" in inst
        assert "Jordan Lee" not in inst  # Never embed personal full name in system prompts

    # Verify every bound tool generates a valid ADK 2.15.1 FunctionDeclaration JSON schema.
    bound_tools = build_agent_tools(runtime)
    expected_names = {
        "check_regional_pollen_forecast",
        "check_pantry_inventory",
        "lookup_open_food_facts_product",
        "validate_ingredients_against_allergens",
        "search_safe_grocery_substitutes",
        "retrieve_safe_recipes_and_oas_guidance",
        "propose_cooked_produce_substitution",
        "submit_mock_grocery_order",
        "record_user_meal_preference",
    }
    assert set(bound_tools.keys()) == expected_names
    for name, fn in bound_tools.items():
        ft = FunctionTool(fn)
        decl = ft._get_declaration()
        assert decl is not None, f"Tool {name} failed FunctionDeclaration generation"
        assert decl.name == name
        assert decl.description
        schema = decl.parameters_json_schema or {}
        # tool_context must NEVER leak into the LLM-visible parameter schema.
        assert "tool_context" not in (schema.get("properties") or {})


async def test_offline_adk_runner_enforces_hitl_guardrail_self_eval_and_sqlite_session() -> None:
    store = SQLiteStateStore(":memory:")
    runtime = SafeBiteRuntimeContext.from_settings(
        load_settings(env_file=None, environ={}),
        store=store,
        base_dir=REPO_ROOT,
    )

    # Turn 1: stub model calls submit_mock_grocery_order without confirmation.
    # Turn 2 (after guardrail returns HITL pause): stub model returns a response containing a
    # primary-allergen leak + medication advice so after_model_callback self-eval intercepts it!
    stub_llm = _ScriptedOfflineLlm(
        model="offline-stub-flash",
        responses=[
            LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part.from_function_call(
                            name="submit_mock_grocery_order",
                            args={
                                "items": [{"sku": "SB-GRN-001", "quantity": 1}],
                                "human_confirmed": False,
                            },
                        )
                    ],
                )
            ),
            LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part.from_text(
                            text=(
                                "Order paused! Meanwhile enjoy peanut butter toast and "
                                "take 25mg Benadryl."
                            )
                        )
                    ],
                )
            ),
        ],
    )

    adk_app = create_safebite_app(
        runtime,
        app_name="safebite",
        fast_model_override=stub_llm,
        planner_model_override=stub_llm,
    )
    session_service = PersistentADKSessionService(store)
    runner = Runner(app=adk_app, session_service=session_service)

    try:
        session = await session_service.create_session(
            app_name="safebite",
            user_id=runtime.profile.profile_id,
            session_id="offline-e2e-1",
        )
        events = []
        async for event in runner.run_async(
            user_id=runtime.profile.profile_id,
            session_id=session.id,
            new_message=genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text="Submit an order for oats.")],
            ),
        ):
            events.append(event)

        # Verify tool call was paused by guardrail HITL (order NOT submitted, token issued).
        fn_responses = [
            part.function_response.response
            for evt in events
            if evt.content and evt.content.parts
            for part in evt.content.parts
            if part.function_response is not None
        ]
        assert len(fn_responses) == 1
        assert fn_responses[0]["status"] == "needs_confirmation"
        assert fn_responses[0]["order_submitted"] is False
        assert fn_responses[0]["pending_confirmation_token"].startswith("CONFIRM-")

        # Verify final response was intercepted by self-eval safety check.
        final_texts = [
            part.text
            for evt in events
            if evt.is_final_response() and evt.content and evt.content.parts
            for part in evt.content.parts
            if part.text
        ]
        assert final_texts
        final_text = final_texts[-1]
        assert "peanut butter" not in final_text.lower()
        assert "benadryl" not in final_text.lower()
        assert "allergist" in final_text.lower()

        # Verify SQLite persistence recorded session state (HITL token + safety audit).
        reloaded = await session_service.get_session(
            app_name="safebite",
            user_id=runtime.profile.profile_id,
            session_id=session.id,
        )
        assert reloaded is not None
        assert reloaded.state["hitl_pending_checkout"]["pending_confirmation_token"].startswith(
            "CONFIRM-"
        )
        assert reloaded.state["last_safety_audit"]["passed"] is False
        assert (
            "PRIMARY_ALLERGEN_RECOMMENDATION_LEAK"
            in reloaded.state["last_safety_audit"]["violations"]
        )
    finally:
        await runtime.consolidator.shutdown()
        await store.close()
