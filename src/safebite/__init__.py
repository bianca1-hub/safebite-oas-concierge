"""SafeBite OAS Concierge — Pollen & Produce Allergy-Aware Meal and Grocery Concierge."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in {"root_agent", "app"}:
        from safebite import agent as _agent_mod

        return getattr(_agent_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["__version__", "app", "root_agent"]
