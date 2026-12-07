"""ADK guardrail callbacks, HITL hooks, and pre-response safety self-evaluation."""

from safebite.callbacks.guardrails import (
    SafeBiteGuardrailPlugin,
    SafeBiteGuardrailPolicy,
    create_after_model_callback,
    create_after_tool_callback,
    create_before_model_callback,
    create_before_tool_callback,
)
from safebite.callbacks.hitl import (
    compute_substitution_confirmation_token,
    evaluate_checkout_hitl_gate,
    evaluate_cooked_substitution_hitl_gate,
    record_user_hitl_approval,
)
from safebite.callbacks.safety_eval import ResponseSafetyAudit, evaluate_response_safety

__all__ = [
    "ResponseSafetyAudit",
    "SafeBiteGuardrailPlugin",
    "SafeBiteGuardrailPolicy",
    "compute_substitution_confirmation_token",
    "create_after_model_callback",
    "create_after_tool_callback",
    "create_before_model_callback",
    "create_before_tool_callback",
    "evaluate_checkout_hitl_gate",
    "evaluate_cooked_substitution_hitl_gate",
    "evaluate_response_safety",
    "record_user_hitl_approval",
]
