"""Multi-agent ADK orchestration, constitutional prompts, and bound tools."""

from __future__ import annotations

from typing import Any

from safebite.agents.orchestration import (
    create_context_gathering_agent,
    create_meal_planner_agent,
    create_meal_planning_pipeline,
    create_pantry_catalog_agent,
    create_pollen_risk_agent,
    create_safebite_app,
    create_safebite_root_agent,
    create_safety_verifier_agent,
    inspect_agent_model_routing,
)
from safebite.agents.prompts import (
    SAFEBITE_CONSTITUTION,
    build_coordinator_instruction,
    build_meal_planner_instruction,
    build_pantry_catalog_instruction,
    build_pollen_risk_instruction,
    build_safety_verifier_instruction,
    format_profile_constraints_block,
)
from safebite.agents.toolset import SafeBiteRuntimeContext, build_agent_tools


def __getattr__(name: str) -> Any:
    if name in {"root_agent", "app"}:
        from safebite import agent as _agent_mod

        return getattr(_agent_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SAFEBITE_CONSTITUTION",
    "SafeBiteRuntimeContext",
    "app",
    "build_agent_tools",
    "build_coordinator_instruction",
    "build_meal_planner_instruction",
    "build_pantry_catalog_instruction",
    "build_pollen_risk_instruction",
    "build_safety_verifier_instruction",
    "create_context_gathering_agent",
    "create_meal_planner_agent",
    "create_meal_planning_pipeline",
    "create_pantry_catalog_agent",
    "create_pollen_risk_agent",
    "create_safebite_app",
    "create_safebite_root_agent",
    "create_safety_verifier_agent",
    "format_profile_constraints_block",
    "inspect_agent_model_routing",
    "root_agent",
]
