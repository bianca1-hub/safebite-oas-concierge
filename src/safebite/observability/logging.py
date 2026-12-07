"""Structured JSON logging with explicit Intent-vs-Outcome tool call events.

All log messages and structured payloads pass through `PIIRedactionMiddleware`
before serialization. Zero bare `print()` calls are used anywhere in SafeBite.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TextIO

from opentelemetry import trace

from safebite.observability.redaction import PIIRedactionMiddleware


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line redacted JSON with active OTEL IDs."""

    def __init__(self, redactor: PIIRedactionMiddleware | None = None) -> None:
        super().__init__()
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()

    def format(self, record: logging.LogRecord) -> str:
        known_names: Sequence[str] = getattr(record, "known_names", ())
        payload: dict[str, Any] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "log"),
            "message": self._redactor.redact_text(record.getMessage(), known_names=known_names),
        }

        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span is not None else None
        if span_ctx is not None and span_ctx.is_valid:
            payload["trace_id"] = f"{span_ctx.trace_id:032x}"
            payload["span_id"] = f"{span_ctx.span_id:016x}"

        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, Mapping):
            redacted = self._redactor.redact_value(event_data, known_names=known_names)
            for key, val in redacted.items():
                if key not in {"timestamp", "level", "logger"}:
                    payload[key] = val

        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
            payload["exception_message"] = self._redactor.redact_text(
                str(record.exc_info[1] or ""),
                known_names=known_names,
            )

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    *,
    logger_name: str = "safebite",
    redactor: PIIRedactionMiddleware | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure a structured JSON logger with automatic PII/PHI redaction.

    Args:
        level: Standard Python logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
        logger_name: Logger hierarchy root to configure.
        redactor: Optional custom ``PIIRedactionMiddleware`` instance.
        stream: Optional destination stream (defaults to ``sys.stderr``).

    Returns:
        Configured ``logging.Logger`` instance.
    """
    target_logger = logging.getLogger(logger_name)
    target_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    target_logger.handlers.clear()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(StructuredJsonFormatter(redactor=redactor))
    target_logger.addHandler(handler)
    target_logger.propagate = False
    return target_logger


def get_logger(name: str = "safebite") -> logging.Logger:
    """Return a SafeBite logger, attaching a JSON handler if unconfigured."""
    root_pkg_logger = logging.getLogger("safebite")
    if not root_pkg_logger.handlers:
        configure_logging()
    return logging.getLogger(name)


def log_tool_intent(
    logger: logging.Logger,
    *,
    tool_name: str,
    intent: str,
    arguments: Mapping[str, Any],
    correlation_id: str | None = None,
    known_names: Sequence[str] = (),
) -> str:
    """Emit an explicit **Intent** structured JSON log event before tool execution.

    Args:
        logger: Structured logger to write to.
        tool_name: Verb-noun tool name being invoked.
        intent: Concise statement of why the tool is being called.
        arguments: Input arguments (automatically scrubbed for PII/secrets).
        correlation_id: Optional request/tool call correlation ID.
        known_names: Optional persona/user names to redact if present.

    Returns:
        Correlation ID linking this intent event to its subsequent outcome event.
    """
    call_id = correlation_id or uuid.uuid4().hex[:12]
    logger.info(
        f"Tool intent: {tool_name}",
        extra={
            "event": "tool_intent",
            "known_names": tuple(known_names),
            "event_data": {
                "phase": "intent",
                "tool_name": tool_name,
                "intent": intent,
                "correlation_id": call_id,
                "arguments": dict(arguments),
            },
        },
    )
    return call_id


def log_tool_outcome(
    logger: logging.Logger,
    *,
    tool_name: str,
    status: str,
    duration_ms: float,
    outcome_summary: Mapping[str, Any],
    correlation_id: str,
    error_code: str | None = None,
    known_names: Sequence[str] = (),
) -> None:
    """Emit an explicit **Outcome** structured JSON log event after tool execution.

    Args:
        logger: Structured logger to write to.
        tool_name: Verb-noun tool name that completed.
        status: High-level outcome status (``ok``, ``blocked``, ``needs_confirmation``,
            ``recovery_required``, or ``error``).
        duration_ms: Execution duration in milliseconds.
        outcome_summary: Structured summary of result fields (redacted automatically).
        correlation_id: Correlation ID returned by ``log_tool_intent``.
        error_code: Optional structured error/recovery code.
        known_names: Optional persona/user names to redact if present.
    """
    log_level = logging.INFO if status in {"ok", "needs_confirmation"} else logging.WARNING
    if status == "error":
        log_level = logging.ERROR

    event_data: dict[str, Any] = {
        "phase": "outcome",
        "tool_name": tool_name,
        "status": status,
        "duration_ms": round(duration_ms, 3),
        "correlation_id": correlation_id,
        "outcome": dict(outcome_summary),
    }
    if error_code:
        event_data["error_code"] = error_code

    logger.log(
        log_level,
        f"Tool outcome: {tool_name} -> {status}",
        extra={
            "event": "tool_outcome",
            "known_names": tuple(known_names),
            "event_data": event_data,
        },
    )
