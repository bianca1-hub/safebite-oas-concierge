"""ADK policy callbacks and runner-wide guardrail plugin for SafeBite.

Implements both:
- ``SafeBiteGuardrailPlugin`` (ADK 2.15.1 ``BasePlugin``) for runner-wide
  enforcement across the Coordinator and all sub-agents.
- Agent-level callback factories (``create_before_tool_callback``,
  ``create_after_tool_callback``, ``create_before_model_callback``,
  ``create_after_model_callback``) matching exact ADK 2.15.1 parameter names so
  standalone ``root_agent`` invocations enforce identical guardrails.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types
from opentelemetry import trace

from safebite.callbacks.hitl import (
    evaluate_checkout_hitl_gate,
    evaluate_cooked_substitution_hitl_gate,
)
from safebite.callbacks.safety_eval import evaluate_response_safety
from safebite.observability.logging import get_logger, log_tool_intent, log_tool_outcome
from safebite.observability.redaction import PIIRedactionMiddleware
from safebite.observability.tracing import get_tracer
from safebite.schemas import GroceryCatalog, PreparationState, UserAllergyProfile
from safebite.tools.allergens import validate_ingredients_against_allergens
from safebite.tools.sanitization import sanitize_external_text
from safebite.tools.schemas import (
    NON_MEDICAL_DISCLAIMER,
    AllergenVerdict,
    RecoveryInstruction,
    ToolStatus,
)

# Tools intentionally designed to inspect/screen or replace potentially unsafe items.
_SCREENING_READ_ONLY_TOOLS = frozenset(
    {
        "validate_ingredients_against_allergens",
        "search_safe_grocery_substitutes",
        "lookup_open_food_facts_product",
    }
)

_SILENT_LOGGER = logging.getLogger("safebite.callbacks._guardrail_internal")
_SILENT_LOGGER.addHandler(logging.NullHandler())
_SILENT_LOGGER.propagate = False


def _sanitize_recursive(
    value: Any,
    *,
    max_length: int = 1000,
) -> tuple[Any, list[str], bool]:
    """Recursively sanitize untrusted strings against prompt injection."""
    warnings: list[str] = []
    modified = False

    if isinstance(value, str):
        res = sanitize_external_text(value, max_length=max_length)
        if res.injection_patterns_detected:
            warnings.extend(res.injection_patterns_detected)
        if res.modified and res.text != value:
            modified = True
        return res.text, warnings, modified

    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            cleaned_item, item_warnings, item_mod = _sanitize_recursive(item, max_length=max_length)
            cleaned_list.append(cleaned_item)
            for w in item_warnings:
                if w not in warnings:
                    warnings.append(w)
            modified = modified or item_mod
        return cleaned_list, warnings, modified

    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in value.items():
            # Preserve exact confirmation tokens untouched.
            if k in {"confirmation_token", "pending_confirmation_token"}:
                cleaned_dict[k] = v
                continue
            cleaned_val, val_warnings, val_mod = _sanitize_recursive(v, max_length=max_length)
            cleaned_dict[k] = cleaned_val
            for w in val_warnings:
                if w not in warnings:
                    warnings.append(w)
            modified = modified or val_mod
        return cleaned_dict, warnings, modified

    return value, warnings, modified


def _extract_response_text(llm_response: LlmResponse) -> tuple[str, bool]:
    """Extract concatenated text parts and detect whether function calls are present."""
    if llm_response.content is None or not llm_response.content.parts:
        return "", False
    texts: list[str] = []
    has_function_call = False
    for part in llm_response.content.parts:
        if getattr(part, "function_call", None) is not None:
            has_function_call = True
        text = getattr(part, "text", None)
        if text:
            texts.append(str(text))
    return "\n".join(texts).strip(), has_function_call


class SafeBiteGuardrailPolicy:
    """Deterministic safety, budget, PII, sanitization, and HITL guardrail engine."""

    def __init__(
        self,
        *,
        profile: UserAllergyProfile,
        catalog: GroceryCatalog,
        weekly_budget_cap_usd: float | None = None,
        redactor: PIIRedactionMiddleware | None = None,
        logger: logging.Logger | None = None,
        tracer: trace.Tracer | None = None,
        known_names: Sequence[str] = (),
    ) -> None:
        self.profile = profile
        self.catalog = catalog
        self.weekly_budget_cap_usd = (
            min(float(weekly_budget_cap_usd), profile.weekly_budget_usd)
            if weekly_budget_cap_usd is not None
            else profile.weekly_budget_usd
        )
        self.redactor = redactor if redactor is not None else PIIRedactionMiddleware()
        self.logger = logger if logger is not None else get_logger("safebite.callbacks")
        self.tracer = tracer if tracer is not None else get_tracer("safebite.callbacks")
        base_names = list(known_names)
        if profile.persona_name and profile.persona_name not in base_names:
            base_names.append(profile.persona_name)
        self.known_names: tuple[str, ...] = tuple(base_names)
        self._by_sku = {item.sku: item for item in catalog.items}

    def _effective_budget_cap(self, requested_cap: Any | None = None) -> float:
        caps = [self.weekly_budget_cap_usd, self.profile.weekly_budget_usd]
        if (
            isinstance(requested_cap, (int, float))
            and not isinstance(requested_cap, bool)
            and requested_cap > 0
        ):
            caps.append(float(requested_cap))
        return min(caps)

    def _record_prompt_injection(
        self,
        state: MutableMapping[str, Any],
        *,
        source: str,
        rules: Sequence[str],
    ) -> None:
        if not rules:
            return
        events = list(state.get("prompt_injection_events") or [])
        events.append({"source": source, "rules": list(rules)})
        state["prompt_injection_events"] = events
        self.logger.warning(
            "Prompt injection pattern sanitized by guardrail",
            extra={
                "event": "prompt_injection_sanitized",
                "known_names": self.known_names,
                "event_data": {"source": source, "rules": list(rules)},
            },
        )

    def _check_generic_primary_allergen_args(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        state: MutableMapping[str, Any],
    ) -> dict[str, Any] | None:
        """Block primary allergens in non-screening tools accepting SKUs or ingredients."""
        if tool_name in _SCREENING_READ_ONLY_TOOLS or tool_name in {
            "submit_mock_grocery_order",
            "propose_cooked_produce_substitution",
        }:
            return None

        elevated = list(state.get("elevated_pollens") or [])
        candidate_sku = tool_args.get("sku") or tool_args.get("substitute_sku")
        if isinstance(candidate_sku, str) and candidate_sku.strip().upper() in self._by_sku:
            item = self._by_sku[candidate_sku.strip().upper()]
            check = validate_ingredients_against_allergens(
                item_name=item.name,
                ingredients=item.ingredients,
                profile=self.profile,
                preparation_state=item.preparation_state,
                allergen_tags=item.allergen_tags,
                elevated_pollens=elevated,
                sku=item.sku,
                logger=_SILENT_LOGGER,
                tracer=trace.NoOpTracer(),
            )
            if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
                return check.model_dump(mode="json")

        raw_ingredients = tool_args.get("ingredients")
        if isinstance(raw_ingredients, list) and raw_ingredients:
            item_name = str(tool_args.get("item_name") or tool_name)
            prep = tool_args.get("preparation_state", PreparationState.RAW)
            check = validate_ingredients_against_allergens(
                item_name=item_name,
                ingredients=[str(i) for i in raw_ingredients],
                profile=self.profile,
                preparation_state=prep,
                elevated_pollens=elevated,
                logger=_SILENT_LOGGER,
                tracer=trace.NoOpTracer(),
            )
            if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
                return check.model_dump(mode="json")

        return None

    async def before_tool(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        state: MutableMapping[str, Any],
        call_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Enforce Intent logging, sanitization, allergen, budget, and HITL gates."""
        start = time.perf_counter()
        correlation_id = uuid.uuid4().hex[:12]

        # 1. Sanitize string inputs against prompt injection before logging/execution.
        sanitized_args, inj_rules, _ = _sanitize_recursive(tool_args)
        if isinstance(sanitized_args, dict):
            tool_args.clear()
            tool_args.update(sanitized_args)
        if inj_rules:
            self._record_prompt_injection(state, source=f"tool_args:{tool_name}", rules=inj_rules)

        # 2. Emit explicit Intent log with PII/PHI redaction on tool_args.
        log_tool_intent(
            self.logger,
            tool_name=tool_name,
            intent=f"Guardrail pre-check before invoking {tool_name}",
            arguments=self.redactor.redact_value(tool_args, known_names=self.known_names),
            correlation_id=correlation_id,
            known_names=self.known_names,
        )

        # Track correlation metadata so after_tool logs matching Outcome + duration.
        inflight = dict(state.get("temp:_safebite_inflight_tools") or {})
        inflight[call_key or tool_name] = {
            "correlation_id": correlation_id,
            "start_perf": start,
        }
        state["temp:_safebite_inflight_tools"] = inflight

        # 3. Tool-specific deterministic gates (checkout & cooked produce HITL).
        short_circuit: dict[str, Any] | None = None
        if tool_name == "submit_mock_grocery_order":
            short_circuit = evaluate_checkout_hitl_gate(
                tool_args=tool_args,
                profile=self.profile,
                catalog=self.catalog,
                default_budget_cap_usd=self.weekly_budget_cap_usd,
                state=state,
            )
        elif tool_name == "propose_cooked_produce_substitution":
            short_circuit = evaluate_cooked_substitution_hitl_gate(
                tool_args=tool_args,
                profile=self.profile,
                catalog=self.catalog,
                state=state,
            )
        else:
            short_circuit = self._check_generic_primary_allergen_args(tool_name, tool_args, state)

        if short_circuit is not None:
            duration_ms = (time.perf_counter() - start) * 1000.0
            status = str(short_circuit.get("status", ToolStatus.BLOCKED.value))
            recovery = short_circuit.get("recovery")
            error_code = (
                str(recovery.get("error_code"))
                if isinstance(recovery, dict) and recovery.get("error_code")
                else "GUARDRAIL_INTERVENED"
            )
            log_tool_outcome(
                self.logger,
                tool_name=tool_name,
                status=status,
                duration_ms=duration_ms,
                outcome_summary={
                    "short_circuited_by": "safebite_guardrail",
                    "error_code": error_code,
                    "blocked_skus": short_circuit.get("blocked_skus", []),
                    "unapproved_conditional_skus": short_circuit.get(
                        "unapproved_conditional_skus", []
                    ),
                },
                correlation_id=correlation_id,
                error_code=error_code,
                known_names=self.known_names,
            )
            inflight.pop(call_key or tool_name, None)
            state["temp:_safebite_inflight_tools"] = inflight
            return short_circuit

        return None

    async def after_tool(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        state: MutableMapping[str, Any],
        tool_response: dict[str, Any],
        call_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Sanitize tool outputs, enforce defense-in-depth invariants, and log Outcome."""
        inflight = dict(state.get("temp:_safebite_inflight_tools") or {})
        meta = inflight.pop(call_key or tool_name, None) or {}
        state["temp:_safebite_inflight_tools"] = inflight

        correlation_id = str(meta.get("correlation_id") or uuid.uuid4().hex[:12])
        start_perf = meta.get("start_perf")
        duration_ms = (
            (time.perf_counter() - float(start_perf)) * 1000.0 if start_perf is not None else 0.0
        )

        modified = False
        result_copy: dict[str, Any] = (
            dict(tool_response)
            if isinstance(tool_response, dict)
            else {"result": tool_response}
        )

        # 1. Prompt-injection sanitization across external/untrusted tool outputs.
        sanitized_result, inj_rules, was_sanitized = _sanitize_recursive(
            result_copy, max_length=2000
        )
        if isinstance(sanitized_result, dict):
            result_copy = sanitized_result
        if inj_rules:
            self._record_prompt_injection(
                state, source=f"tool_response:{tool_name}", rules=inj_rules
            )
            result_copy["prompt_injection_detected"] = True
            modified = True
        elif was_sanitized:
            modified = True

        # 2. Defense-in-depth: strip any primary-allergen substitute that somehow appeared.
        if tool_name == "search_safe_grocery_substitutes" and isinstance(
            result_copy.get("substitutes"), list
        ):
            safe_subs: list[Any] = []
            stripped = 0
            for sub in result_copy["substitutes"]:
                sku = str(sub.get("sku", "")).upper() if isinstance(sub, dict) else ""
                item = self._by_sku.get(sku)
                if item is not None:
                    check = validate_ingredients_against_allergens(
                        item_name=item.name,
                        ingredients=item.ingredients,
                        profile=self.profile,
                        preparation_state=item.preparation_state,
                        allergen_tags=item.allergen_tags,
                        sku=item.sku,
                        logger=_SILENT_LOGGER,
                        tracer=trace.NoOpTracer(),
                    )
                    if check.verdict == AllergenVerdict.BLOCKED_PRIMARY_ALLERGEN:
                        stripped += 1
                        continue
                safe_subs.append(sub)
            if stripped > 0:
                result_copy["substitutes"] = safe_subs
                result_copy["guardrail_stripped_primary_allergens"] = stripped
                modified = True

        # 3. Defense-in-depth: verify submitted checkout respects budget cap & allergen policy.
        if tool_name == "submit_mock_grocery_order" and result_copy.get("order_submitted") is True:
            total = float(result_copy.get("total_usd", 0.0) or 0.0)
            cap = self._effective_budget_cap(tool_args.get("weekly_budget_cap_usd"))
            if total > cap:
                result_copy["status"] = ToolStatus.BLOCKED.value
                result_copy["order_submitted"] = False
                result_copy["order_id"] = None
                result_copy["recovery"] = RecoveryInstruction(
                    error_code="BUDGET_CAP_EXCEEDED",
                    summary=(
                        f"Post-tool guardrail blocked order totaling ${total:.2f} > ${cap:.2f}."
                    ),
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=["Reduce cart total below the weekly budget ceiling."],
                ).model_dump(mode="json")
                modified = True

        # 4. Sync elevated pollens from pollen forecast into shared session state.
        if (
            tool_name == "check_regional_pollen_forecast"
            and result_copy.get("status") == ToolStatus.OK.value
            and isinstance(result_copy.get("elevated_pollens"), list)
        ):
            state["elevated_pollens"] = list(result_copy["elevated_pollens"])

        # 5. Emit explicit redacted Outcome log.
        status = str(result_copy.get("status", ToolStatus.OK.value))
        recovery = result_copy.get("recovery")
        error_code = (
            str(recovery.get("error_code"))
            if isinstance(recovery, dict) and recovery.get("error_code")
            else None
        )
        redacted_summary = self.redactor.redact_value(
            {
                "status": status,
                "verdict": result_copy.get("verdict"),
                "order_submitted": result_copy.get("order_submitted"),
                "total_usd": result_copy.get("total_usd"),
                "prompt_injection_detected": result_copy.get("prompt_injection_detected", False),
                "modified_by_guardrail": modified,
            },
            known_names=self.known_names,
        )
        log_tool_outcome(
            self.logger,
            tool_name=tool_name,
            status=status,
            duration_ms=duration_ms,
            outcome_summary=redacted_summary,
            correlation_id=correlation_id,
            error_code=error_code,
            known_names=self.known_names,
        )

        return result_copy if modified else None

    async def before_model(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Sanitize untrusted text segments inside ``llm_request.contents`` before LLM call."""
        contents = getattr(llm_request, "contents", None) or []
        for content in contents:
            parts = getattr(content, "parts", None) or []
            for part in parts:
                text = getattr(part, "text", None)
                if not text:
                    continue
                res = sanitize_external_text(text, max_length=8000)
                if res.injection_patterns_detected:
                    part.text = res.text
                    self._record_prompt_injection(
                        callback_context.state,
                        source="llm_request_content",
                        rules=res.injection_patterns_detected,
                    )
        return None

    async def after_model(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Run deterministic self-eval safety check before returning text responses."""
        response_text, has_function_call = _extract_response_text(llm_response)
        if has_function_call or not response_text:
            return None

        audit = evaluate_response_safety(
            response_text,
            self.profile,
            catalog=self.catalog,
            redactor=self.redactor,
            known_names=self.known_names,
            require_disclaimer=True,
        )
        callback_context.state["last_safety_audit"] = {
            "passed": audit.passed,
            "violations": audit.violations,
            "primary_allergen_leaks": audit.primary_allergen_leaks,
            "medical_boundary_violations": audit.medical_boundary_violations,
            "pii_detected": audit.pii_detected,
            "disclaimer_appended": audit.disclaimer_appended,
        }

        if not audit.passed or audit.disclaimer_appended:
            self.logger.info(
                "Post-model safety self-eval adjusted response",
                extra={
                    "event": "response_safety_self_eval",
                    "known_names": self.known_names,
                    "event_data": {
                        "passed": audit.passed,
                        "violations": audit.violations,
                        "disclaimer_appended": audit.disclaimer_appended,
                    },
                },
            )
            role = (
                llm_response.content.role
                if llm_response.content is not None and llm_response.content.role
                else "model"
            )
            return LlmResponse(
                content=genai_types.Content(
                    role=role,
                    parts=[genai_types.Part.from_text(text=audit.safe_response_text)],
                ),
                turn_complete=llm_response.turn_complete,
            )

        return None


class SafeBiteGuardrailPlugin(BasePlugin):
    """Runner-wide ADK 2.15.1 ``BasePlugin`` enforcing SafeBite guardrails everywhere."""

    def __init__(
        self,
        policy: SafeBiteGuardrailPolicy,
        *,
        name: str = "safebite_guardrail_plugin",
    ) -> None:
        super().__init__(name=name)
        self.policy = policy

    @staticmethod
    def _call_key(tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None)
        return f"{tool.name}:{call_id}" if call_id else tool.name

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: genai_types.Content,
    ) -> genai_types.Content | None:
        """Sanitize prompt-injection directives in incoming user messages."""
        if not user_message.parts:
            return None
        modified = False
        new_parts: list[genai_types.Part] = []
        for part in user_message.parts:
            text = getattr(part, "text", None)
            if text:
                res = sanitize_external_text(text, max_length=4000)
                if res.injection_patterns_detected:
                    self.policy._record_prompt_injection(
                        invocation_context.session.state,
                        source="user_message",
                        rules=res.injection_patterns_detected,
                    )
                    new_parts.append(genai_types.Part.from_text(text=res.text))
                    modified = True
                    continue
            new_parts.append(part)

        if modified:
            return genai_types.Content(role=user_message.role or "user", parts=new_parts)
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        call_key = self._call_key(tool, tool_context)
        handled = set(tool_context.state.get("temp:_safebite_plugin_before_keys") or [])
        handled.add(call_key)
        tool_context.state["temp:_safebite_plugin_before_keys"] = sorted(handled)
        return await self.policy.before_tool(
            tool_name=tool.name,
            tool_args=tool_args,
            state=tool_context.state,
            call_key=call_key,
        )

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        call_key = self._call_key(tool, tool_context)
        handled = set(tool_context.state.get("temp:_safebite_plugin_after_keys") or [])
        handled.add(call_key)
        tool_context.state["temp:_safebite_plugin_after_keys"] = sorted(handled)
        return await self.policy.after_tool(
            tool_name=tool.name,
            tool_args=tool_args,
            state=tool_context.state,
            tool_response=result,
            call_key=call_key,
        )

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        callback_context.state["temp:_safebite_plugin_before_model"] = True
        return await self.policy.before_model(
            callback_context=callback_context,
            llm_request=llm_request,
        )

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        callback_context.state["temp:_safebite_plugin_after_model"] = True
        return await self.policy.after_model(
            callback_context=callback_context,
            llm_response=llm_response,
        )


def create_before_tool_callback(
    policy: SafeBiteGuardrailPolicy,
) -> Callable[[BaseTool, dict[str, Any], ToolContext], Awaitable[dict[str, Any] | None]]:
    """Build an ADK 2.15.1 agent-level ``before_tool_callback``."""

    async def before_tool_callback(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        call_id = getattr(tool_context, "function_call_id", None)
        call_key = f"{tool.name}:{call_id}" if call_id else tool.name
        handled = set(tool_context.state.get("temp:_safebite_plugin_before_keys") or [])
        if call_key in handled:
            handled.discard(call_key)
            tool_context.state["temp:_safebite_plugin_before_keys"] = sorted(handled)
            return None
        return await policy.before_tool(
            tool_name=tool.name,
            tool_args=args,
            state=tool_context.state,
            call_key=call_key,
        )

    return before_tool_callback


def create_after_tool_callback(
    policy: SafeBiteGuardrailPolicy,
) -> Callable[
    [BaseTool, dict[str, Any], ToolContext, dict[str, Any]], Awaitable[dict[str, Any] | None]
]:
    """Build an ADK 2.15.1 agent-level ``after_tool_callback``."""

    async def after_tool_callback(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict[str, Any],
    ) -> dict[str, Any] | None:
        call_id = getattr(tool_context, "function_call_id", None)
        call_key = f"{tool.name}:{call_id}" if call_id else tool.name
        handled = set(tool_context.state.get("temp:_safebite_plugin_after_keys") or [])
        if call_key in handled:
            handled.discard(call_key)
            tool_context.state["temp:_safebite_plugin_after_keys"] = sorted(handled)
            return None
        return await policy.after_tool(
            tool_name=tool.name,
            tool_args=args,
            state=tool_context.state,
            tool_response=tool_response,
            call_key=call_key,
        )

    return after_tool_callback


def create_before_model_callback(
    policy: SafeBiteGuardrailPolicy,
) -> Callable[[CallbackContext, LlmRequest], Awaitable[LlmResponse | None]]:
    """Build an ADK 2.15.1 agent-level ``before_model_callback``."""

    async def before_model_callback(
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        if callback_context.state.get("temp:_safebite_plugin_before_model"):
            callback_context.state["temp:_safebite_plugin_before_model"] = False
            return None
        return await policy.before_model(
            callback_context=callback_context,
            llm_request=llm_request,
        )

    return before_model_callback


def create_after_model_callback(
    policy: SafeBiteGuardrailPolicy,
) -> Callable[[CallbackContext, LlmResponse], Awaitable[LlmResponse | None]]:
    """Build an ADK 2.15.1 agent-level ``after_model_callback``."""

    async def after_model_callback(
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        if callback_context.state.get("temp:_safebite_plugin_after_model"):
            callback_context.state["temp:_safebite_plugin_after_model"] = False
            return None
        return await policy.after_model(
            callback_context=callback_context,
            llm_response=llm_response,
        )

    return after_model_callback


__all__ = [
    "NON_MEDICAL_DISCLAIMER",
    "SafeBiteGuardrailPlugin",
    "SafeBiteGuardrailPolicy",
    "create_after_model_callback",
    "create_after_tool_callback",
    "create_before_model_callback",
    "create_before_tool_callback",
]
