"""OpenTelemetry distributed tracing setup and tool/turn instrumentation.

Supports deterministic local JSON span export (for local dev and CI tests) and
optional Google Cloud Trace export when `ENABLE_CLOUD_TRACE=true`.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TextIO

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode

from safebite.observability.logging import get_logger, log_tool_intent, log_tool_outcome
from safebite.observability.redaction import PIIRedactionMiddleware

_ACTIVE_PROVIDER: TracerProvider | None = None


class JsonSpanExporter(SpanExporter):
    """Exports OpenTelemetry spans as redacted single-line JSON records."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        sink: list[dict[str, Any]] | None = None,
        redactor: PIIRedactionMiddleware | None = None,
    ) -> None:
        self._stream = stream
        self._sink = sink
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            ctx = span.get_span_context()
            parent = span.parent
            duration_ms = 0.0
            if span.start_time is not None and span.end_time is not None:
                duration_ms = round((span.end_time - span.start_time) / 1_000_000.0, 3)

            record: dict[str, Any] = {
                "name": span.name,
                "trace_id": f"{ctx.trace_id:032x}" if ctx is not None else None,
                "span_id": f"{ctx.span_id:016x}" if ctx is not None else None,
                "parent_span_id": f"{parent.span_id:016x}" if parent is not None else None,
                "duration_ms": duration_ms,
                "status": span.status.status_code.name,
                "attributes": self._redactor.redact_value(dict(span.attributes or {})),
                "events": [
                    {
                        "name": evt.name,
                        "attributes": self._redactor.redact_value(dict(evt.attributes or {})),
                    }
                    for evt in span.events
                ],
            }
            if self._sink is not None:
                self._sink.append(record)
            if self._stream is not None:
                self._stream.write(json.dumps(record, default=str) + "\n")
                self._stream.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def configure_tracing(
    service_name: str = "safebite-oas-concierge",
    *,
    enable_cloud_trace: bool = False,
    project_id: str | None = None,
    enable_console_exporter: bool = False,
    console_stream: TextIO | None = None,
    span_exporter: SpanExporter | None = None,
    set_global_provider: bool = False,
    redactor: PIIRedactionMiddleware | None = None,
) -> TracerProvider:
    """Create and configure an OpenTelemetry ``TracerProvider``.

    Args:
        service_name: Logical service name attached to span resource metadata.
        enable_cloud_trace: Whether to attach the optional GCP Cloud Trace exporter.
        project_id: Parameterized GCP project ID required by Cloud Trace.
        enable_console_exporter: If ``True``, export spans as JSON lines to a stream.
        console_stream: Optional output stream (defaults to ``sys.stderr``).
        span_exporter: Optional custom ``SpanExporter`` (e.g., in-memory test exporter).
        set_global_provider: If ``True``, register as the global OpenTelemetry provider.
        redactor: Optional ``PIIRedactionMiddleware`` for scrubbing exported spans.

    Returns:
        Configured ``TracerProvider``.
    """
    global _ACTIVE_PROVIDER
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))

    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    if enable_console_exporter:
        exporter = JsonSpanExporter(
            stream=console_stream if console_stream is not None else sys.stderr,
            redactor=redactor,
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))

    if enable_cloud_trace and project_id:
        try:
            from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-untyped]
                CloudTraceSpanExporter,
            )

            cloud_exporter = CloudTraceSpanExporter(project_id=project_id)
            provider.add_span_processor(BatchSpanProcessor(cloud_exporter))
        except Exception as exc:
            get_logger("safebite.observability.tracing").warning(
                "Cloud Trace exporter unavailable; continuing with local tracing",
                extra={
                    "event": "cloud_trace_fallback",
                    "event_data": {"error_type": type(exc).__name__},
                },
            )

    _ACTIVE_PROVIDER = provider
    if set_global_provider:
        trace.set_tracer_provider(provider)
    return provider


def get_tracer(name: str = "safebite", *, provider: TracerProvider | None = None) -> trace.Tracer:
    """Return an OpenTelemetry tracer bound to the active or supplied provider."""
    effective_provider = provider or _ACTIVE_PROVIDER
    if effective_provider is not None:
        return effective_provider.get_tracer(name)
    return trace.get_tracer(name)


@dataclass
class ToolCallOutcomeRecorder:
    """Mutable outcome handle yielded inside ``instrument_tool_call``."""

    correlation_id: str
    status: str = "ok"
    error_code: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def record(
        self,
        *,
        status: str,
        summary: Mapping[str, Any] | None = None,
        error_code: str | None = None,
    ) -> None:
        """Record the finalized tool call outcome before the context exits."""
        self.status = status
        self.error_code = error_code
        if summary is not None:
            self.summary = dict(summary)


@contextmanager
def instrument_tool_call(
    tool_name: str,
    intent: str,
    arguments: Mapping[str, Any],
    *,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
    redactor: PIIRedactionMiddleware | None = None,
    known_names: Sequence[str] = (),
) -> Iterator[ToolCallOutcomeRecorder]:
    """Trace a tool execution with OpenTelemetry and Intent/Outcome JSON logs.

    Args:
        tool_name: Specific verb-noun name of the tool being called.
        intent: Human-readable statement of the tool call's intent.
        arguments: Tool input arguments (redacted before logging/tracing).
        logger: Optional logger override (defaults to ``safebite.tools``).
        tracer: Optional OpenTelemetry tracer override.
        redactor: Optional PII/PHI redaction middleware.
        known_names: Optional persona/user names to redact.

    Yields:
        ``ToolCallOutcomeRecorder`` used by the caller to report outcome metadata.
    """
    active_logger = logger if logger is not None else get_logger("safebite.tools")
    active_tracer = tracer if tracer is not None else get_tracer("safebite.tools")
    active_redactor = redactor if redactor is not None else PIIRedactionMiddleware()
    correlation_id = uuid.uuid4().hex[:12]
    recorder = ToolCallOutcomeRecorder(correlation_id=correlation_id)
    start = time.perf_counter()

    with active_tracer.start_as_current_span(f"tool.{tool_name}") as span:
        redacted_intent = active_redactor.redact_text(intent, known_names=known_names)
        span.set_attribute("safebite.tool.name", tool_name)
        span.set_attribute("safebite.tool.intent", redacted_intent)
        span.set_attribute("safebite.correlation_id", correlation_id)
        span.add_event("tool.intent", {"intent": redacted_intent})

        log_tool_intent(
            active_logger,
            tool_name=tool_name,
            intent=redacted_intent,
            arguments=arguments,
            correlation_id=correlation_id,
            known_names=known_names,
        )

        try:
            yield recorder
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            span.set_attribute("safebite.tool.status", "error")
            span.set_attribute("safebite.tool.error_type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            span.add_event("tool.outcome", {"status": "error", "error_type": type(exc).__name__})
            log_tool_outcome(
                active_logger,
                tool_name=tool_name,
                status="error",
                duration_ms=duration_ms,
                outcome_summary={"error_type": type(exc).__name__},
                correlation_id=correlation_id,
                error_code="UNHANDLED_EXCEPTION",
                known_names=known_names,
            )
            raise
        else:
            duration_ms = (time.perf_counter() - start) * 1000.0
            span.set_attribute("safebite.tool.status", recorder.status)
            span.set_attribute("safebite.tool.duration_ms", round(duration_ms, 3))
            if recorder.error_code:
                span.set_attribute("safebite.tool.error_code", recorder.error_code)
            if recorder.status == "error":
                span.set_status(Status(StatusCode.ERROR, recorder.error_code or "error"))
            else:
                span.set_status(Status(StatusCode.OK))
            span.add_event(
                "tool.outcome",
                {
                    "status": recorder.status,
                    "error_code": recorder.error_code or "",
                },
            )
            log_tool_outcome(
                active_logger,
                tool_name=tool_name,
                status=recorder.status,
                duration_ms=duration_ms,
                outcome_summary=recorder.summary,
                correlation_id=correlation_id,
                error_code=recorder.error_code,
                known_names=known_names,
            )


@contextmanager
def agent_turn_span(
    agent_name: str,
    *,
    session_id: str | None = None,
    tracer: trace.Tracer | None = None,
) -> Iterator[trace.Span]:
    """Create an OpenTelemetry span representing a single agent turn."""
    active_tracer = tracer if tracer is not None else get_tracer("safebite.agents")
    with active_tracer.start_as_current_span(f"agent.{agent_name}") as span:
        span.set_attribute("safebite.agent.name", agent_name)
        if session_id:
            span.set_attribute("safebite.session.id", session_id)
        yield span
