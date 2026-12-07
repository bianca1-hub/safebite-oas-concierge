"""Multi-agent ADK orchestration for SafeBite OAS Concierge.

Architecture:
- Coordinator ``LlmAgent`` (``FAST_MODEL``)
  ├── ``ParallelAgent`` (``context_gathering_parallel_agent``)
  │     ├── ``PollenRiskAgent`` (``FAST_MODEL``)
  │     └── ``PantryCatalogAgent`` (``FAST_MODEL``)
  └── ``SequentialAgent`` (``meal_planning_verification_pipeline``)
        ├── ``MealPlannerAgent`` (``PLANNER_MODEL`` — strategic Pro routing)
        └── ``SafetyVerifierAgent`` (``FAST_MODEL`` — fast deterministic audit)

All agents use factory functions so test suites and runners can instantiate
fresh agent graphs without parent-attachment collisions.
"""

from __future__ import annotations

from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, ParallelAgent, SequentialAgent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.models.base_llm import BaseLlm
from google.genai import types as genai_types

from safebite.agents.prompts import (
    build_coordinator_instruction,
    build_meal_planner_instruction,
    build_pantry_catalog_instruction,
    build_pollen_risk_instruction,
    build_safety_verifier_instruction,
)
from safebite.agents.toolset import SafeBiteRuntimeContext, build_agent_tools
from safebite.callbacks.guardrails import (
    SafeBiteGuardrailPlugin,
    SafeBiteGuardrailPolicy,
    create_after_model_callback,
    create_after_tool_callback,
    create_before_model_callback,
    create_before_tool_callback,
)
from safebite.memory.compaction import build_adk_compaction_config

ModelSpec = str | BaseLlm


def _build_policy(runtime: SafeBiteRuntimeContext) -> SafeBiteGuardrailPolicy:
    return SafeBiteGuardrailPolicy(
        profile=runtime.profile,
        catalog=runtime.catalog,
        weekly_budget_cap_usd=runtime.settings.weekly_budget_cap_usd,
        redactor=runtime.redactor,
        logger=runtime.logger,
        tracer=runtime.tracer,
    )


def _attach_guardrail_kwargs(policy: SafeBiteGuardrailPolicy) -> dict[str, Any]:
    return {
        "before_tool_callback": create_before_tool_callback(policy),
        "after_tool_callback": create_after_tool_callback(policy),
        "before_model_callback": create_before_model_callback(policy),
        "after_model_callback": create_after_model_callback(policy),
    }


def create_pollen_risk_agent(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    model_override: ModelSpec | None = None,
) -> LlmAgent:
    """Create ``PollenRiskAgent`` routed to ``FAST_MODEL``."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return LlmAgent(
        name="pollen_risk_agent",
        model=model_override if model_override is not None else runtime.settings.fast_model,
        description=(
            "Fetches regional pollen forecasts via Open-Meteo and identifies currently "
            "elevated pollens linked to the user's OAS sensitivities."
        ),
        instruction=build_pollen_risk_instruction(runtime.profile),
        tools=[bound_tools["check_regional_pollen_forecast"]],
        output_key="pollen_risk_summary",
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.1),
        **_attach_guardrail_kwargs(active_policy),
    )


def create_pantry_catalog_agent(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    model_override: ModelSpec | None = None,
) -> LlmAgent:
    """Create ``PantryCatalogAgent`` routed to ``FAST_MODEL``."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return LlmAgent(
        name="pantry_catalog_agent",
        model=model_override if model_override is not None else runtime.settings.fast_model,
        description=(
            "Inspects local/persisted pantry inventory, retrieves safe low-OAS recipes and "
            "OAS rules, searches safe grocery substitutes, and checks Open Food Facts barcodes."
        ),
        instruction=build_pantry_catalog_instruction(runtime.profile),
        tools=[
            bound_tools["check_pantry_inventory"],
            bound_tools["search_safe_grocery_substitutes"],
            bound_tools["lookup_open_food_facts_product"],
            bound_tools["retrieve_safe_recipes_and_oas_guidance"],
        ],
        output_key="pantry_catalog_summary",
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.1),
        **_attach_guardrail_kwargs(active_policy),
    )


def create_context_gathering_agent(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    fast_model_override: ModelSpec | None = None,
) -> ParallelAgent:
    """Create ``ParallelAgent`` running pollen risk and pantry/catalog agents concurrently."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return ParallelAgent(
        name="context_gathering_parallel_agent",
        description=(
            "Runs regional pollen risk forecasting and pantry/catalog research in parallel "
            "to populate session state before meal planning."
        ),
        sub_agents=[
            create_pollen_risk_agent(
                runtime,
                tools=bound_tools,
                policy=active_policy,
                model_override=fast_model_override,
            ),
            create_pantry_catalog_agent(
                runtime,
                tools=bound_tools,
                policy=active_policy,
                model_override=fast_model_override,
            ),
        ],
    )


def create_meal_planner_agent(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    model_override: ModelSpec | None = None,
) -> LlmAgent:
    """Create ``MealPlannerAgent`` routed to ``PLANNER_MODEL`` (Gemini Pro)."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return LlmAgent(
        name="meal_planner_agent",
        model=model_override if model_override is not None else runtime.settings.planner_model,
        description=(
            "Multi-constraint weekly meal planner synthesizing pollen risk, pantry staples, "
            "dietary preferences, OAS rules, and weekly budget limits."
        ),
        instruction=build_meal_planner_instruction(
            runtime.profile,
            weekly_budget_cap_usd=runtime.settings.weekly_budget_cap_usd,
        ),
        tools=[
            bound_tools["search_safe_grocery_substitutes"],
            bound_tools["retrieve_safe_recipes_and_oas_guidance"],
            bound_tools["propose_cooked_produce_substitution"],
        ],
        output_key="draft_meal_plan",
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.3),
        **_attach_guardrail_kwargs(active_policy),
    )


def create_safety_verifier_agent(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    model_override: ModelSpec | None = None,
) -> LlmAgent:
    """Create ``SafetyVerifierAgent`` routed to ``FAST_MODEL``."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return LlmAgent(
        name="safety_verifier_agent",
        model=model_override if model_override is not None else runtime.settings.fast_model,
        description=(
            "Deterministically verifies every planned meal and cart SKU against primary "
            "allergens, OAS rules, weekly budget cap, and HITL confirmation gates."
        ),
        instruction=build_safety_verifier_instruction(
            runtime.profile,
            weekly_budget_cap_usd=runtime.settings.weekly_budget_cap_usd,
        ),
        tools=[
            bound_tools["validate_ingredients_against_allergens"],
            bound_tools["search_safe_grocery_substitutes"],
            bound_tools["propose_cooked_produce_substitution"],
            bound_tools["submit_mock_grocery_order"],
        ],
        output_key="verified_meal_plan",
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.1),
        **_attach_guardrail_kwargs(active_policy),
    )


def create_meal_planning_pipeline(
    runtime: SafeBiteRuntimeContext,
    *,
    tools: dict[str, Any] | None = None,
    policy: SafeBiteGuardrailPolicy | None = None,
    fast_model_override: ModelSpec | None = None,
    planner_model_override: ModelSpec | None = None,
) -> SequentialAgent:
    """Create ``SequentialAgent`` chaining ``MealPlannerAgent`` -> ``SafetyVerifierAgent``."""
    bound_tools = tools if tools is not None else build_agent_tools(runtime)
    active_policy = policy if policy is not None else _build_policy(runtime)
    return SequentialAgent(
        name="meal_planning_verification_pipeline",
        description=(
            "Sequentially drafts a multi-constraint weekly meal plan on Pro, then "
            "deterministically verifies all ingredients, OAS rules, budget, and HITL gates."
        ),
        sub_agents=[
            create_meal_planner_agent(
                runtime,
                tools=bound_tools,
                policy=active_policy,
                model_override=planner_model_override,
            ),
            create_safety_verifier_agent(
                runtime,
                tools=bound_tools,
                policy=active_policy,
                model_override=fast_model_override,
            ),
        ],
    )


def create_safebite_root_agent(
    runtime: SafeBiteRuntimeContext | None = None,
    *,
    policy: SafeBiteGuardrailPolicy | None = None,
    fast_model_override: ModelSpec | None = None,
    planner_model_override: ModelSpec | None = None,
) -> LlmAgent:
    """Create the root SafeBite Coordinator ``LlmAgent`` and complete sub-agent graph."""
    active_runtime = runtime if runtime is not None else SafeBiteRuntimeContext.from_settings()
    bound_tools = build_agent_tools(active_runtime)
    active_policy = policy if policy is not None else _build_policy(active_runtime)

    parallel_gather = create_context_gathering_agent(
        active_runtime,
        tools=bound_tools,
        policy=active_policy,
        fast_model_override=fast_model_override,
    )
    sequential_plan_verify = create_meal_planning_pipeline(
        active_runtime,
        tools=bound_tools,
        policy=active_policy,
        fast_model_override=fast_model_override,
        planner_model_override=planner_model_override,
    )

    return LlmAgent(
        name="safebite_coordinator",
        model=(
            fast_model_override
            if fast_model_override is not None
            else active_runtime.settings.fast_model
        ),
        description=(
            "SafeBite OAS Concierge coordinator orchestrating parallel pollen/pantry "
            "gathering and sequential meal planning + deterministic safety verification."
        ),
        instruction=build_coordinator_instruction(
            active_runtime.profile,
            weekly_budget_cap_usd=active_runtime.settings.weekly_budget_cap_usd,
        ),
        tools=[
            bound_tools["record_user_meal_preference"],
            bound_tools["propose_cooked_produce_substitution"],
            bound_tools["submit_mock_grocery_order"],
        ],
        sub_agents=[parallel_gather, sequential_plan_verify],
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.1),
        **_attach_guardrail_kwargs(active_policy),
    )


def create_safebite_app(
    runtime: SafeBiteRuntimeContext | None = None,
    *,
    app_name: str = "safebite",
    compaction_config: EventsCompactionConfig | None = None,
    fast_model_override: ModelSpec | None = None,
    planner_model_override: ModelSpec | None = None,
) -> App:
    """Build a complete ADK 2.15.1 ``App`` with plugins, compaction, and resumability."""
    active_runtime = runtime if runtime is not None else SafeBiteRuntimeContext.from_settings()
    policy = _build_policy(active_runtime)
    root_agent = create_safebite_root_agent(
        active_runtime,
        policy=policy,
        fast_model_override=fast_model_override,
        planner_model_override=planner_model_override,
    )
    plugin = SafeBiteGuardrailPlugin(policy=policy)
    effective_compaction = (
        compaction_config
        if compaction_config is not None
        else build_adk_compaction_config(
            redactor=active_runtime.redactor,
            known_names=policy.known_names,
        )
    )
    return App(
        name=app_name,
        root_agent=root_agent,
        plugins=[plugin],
        events_compaction_config=effective_compaction,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


def inspect_agent_model_routing(root: BaseAgent) -> dict[str, str]:
    """Walk an ADK agent hierarchy and map every ``LlmAgent.name`` to its configured model."""
    routing: dict[str, str] = {}

    def _walk(agent: BaseAgent) -> None:
        if isinstance(agent, LlmAgent):
            model = agent.model
            routing[agent.name] = (
                model if isinstance(model, str) else getattr(model, "model", str(model))
            )
        for child in getattr(agent, "sub_agents", []) or []:
            _walk(child)

    _walk(root)
    return routing
