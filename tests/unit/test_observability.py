"""Unit tests for structured JSON logging, OTEL tracing, and PII/PHI redaction."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path

import pytest

from safebite.observability import (
    JsonSpanExporter,
    PIIRedactionMiddleware,
    agent_turn_span,
    configure_logging,
    configure_tracing,
    get_tracer,
    instrument_tool_call,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeDLPClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, str, str]] = []

    def deidentify_text(self, project_id: str, location: str, text: str) -> str:
        self.calls.append((project_id, location, text))
        if self.fail:
            raise RuntimeError("Simulated Cloud DLP outage")
        return text.replace("Jordan Rivera", "[PERSON_NAME]")


def test_local_redactor_scrubs_pii_phi_and_preserves_catalog_tokens() -> None:
    redactor = PIIRedactionMiddleware()
    raw = (
        "Contact my name is Alice Johnson at alice.johnson@example.org or (206) 555-0194. "
        "Deliver to 742 Evergreen Terrace Apt 4B. DOB: 1989-04-12. MRN-884210. "
        "Health note: prescribed an EpiPen 0.3mg and taking daily cetirizine. "
        "Keep SKU SB-PRD-002 ($6.49) near 47.6062, -122.3321."
    )
    scrubbed = redactor.redact_text(raw, known_names=["Alice Johnson"])

    for leaked in [
        "Alice Johnson",
        "alice.johnson@example.org",
        "555-0194",
        "742 Evergreen Terrace",
        "1989-04-12",
        "MRN-884210",
        "EpiPen",
        "cetirizine",
    ]:
        assert leaked not in scrubbed

    # Catalog SKUs, prices, and coordinates remain intact
    assert "SB-PRD-002" in scrubbed
    assert "$6.49" in scrubbed
    assert "47.6062" in scrubbed
    assert "-122.3321" in scrubbed
    assert redactor.stats.replacements >= 6


def test_redactor_scrubs_sensitive_dict_keys_recursively() -> None:
    redactor = PIIRedactionMiddleware()
    payload = {
        "sku": "SB-PRD-002",
        "persona_name": "Jordan Lee",
        "email": "jordan@example.com",
        "personal_health_notes": "Oral tingling after raw Fuji apple in April",
        "nested": {
            "google_api_key": "synthetic-secret-token",
            "safe_note": "Prefers Mediterranean weeknight meals",
        },
    }
    scrubbed = redactor.redact_value(payload)
    assert scrubbed["sku"] == "SB-PRD-002"
    assert scrubbed["persona_name"] == "[REDACTED_PII]"
    assert scrubbed["email"] == "[REDACTED_PII]"
    assert scrubbed["personal_health_notes"] == "[REDACTED_HEALTH_NOTE]"
    assert scrubbed["nested"]["google_api_key"] == "[REDACTED_SECRET]"
    assert scrubbed["nested"]["safe_note"] == "Prefers Mediterranean weeknight meals"


def test_cloud_dlp_adapter_used_and_falls_back_cleanly() -> None:
    dlp = _FakeDLPClient()
    redactor = PIIRedactionMiddleware(
        enable_cloud_dlp=True,
        project_id="demo-project",
        dlp_client=dlp,
    )
    out = redactor.redact_text("Jordan Rivera email is jordan@example.org")
    assert "Jordan Rivera" not in out
    assert "jordan@example.org" not in out
    assert "[PERSON_NAME]" in out
    assert "[REDACTED_EMAIL]" in out
    assert redactor.stats.cloud_dlp_calls == 1
    assert redactor.stats.cloud_dlp_fallbacks == 0

    failing_dlp = _FakeDLPClient(fail=True)
    fallback_redactor = PIIRedactionMiddleware(
        enable_cloud_dlp=True,
        project_id="demo-project",
        dlp_client=failing_dlp,
    )
    fallback_out = fallback_redactor.redact_text("Email: test.user@example.org")
    assert "test.user@example.org" not in fallback_out
    assert "[REDACTED_EMAIL]" in fallback_out
    assert fallback_redactor.stats.cloud_dlp_fallbacks == 1


def test_instrument_tool_call_emits_intent_outcome_json_logs_and_otel_spans() -> None:
    log_stream = io.StringIO()
    span_sink: list[dict] = []
    redactor = PIIRedactionMiddleware()

    logger = configure_logging(
        "INFO",
        logger_name="safebite.test.obs",
        redactor=redactor,
        stream=log_stream,
    )
    provider = configure_tracing(
        "safebite-test",
        span_exporter=JsonSpanExporter(sink=span_sink, redactor=redactor),
    )
    tracer = get_tracer("safebite.test", provider=provider)

    with agent_turn_span("coordinator", session_id="sess-001", tracer=tracer):
        with instrument_tool_call(
            "search_safe_grocery_substitutes",
            intent="Find safe fruit for user@example.org",
            arguments={
                "target_sku": "SB-PRD-001",
                "email": "user@example.org",
                "personal_health_notes": "itchy throat with raw apple",
            },
            logger=logger,
            tracer=tracer,
            redactor=redactor,
        ) as outcome:
            outcome.record(status="ok", summary={"returned_count": 2})

    lines = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert len(lines) == 2
    intent_log, outcome_log = lines

    assert intent_log["event"] == "tool_intent"
    assert intent_log["phase"] == "intent"
    assert outcome_log["event"] == "tool_outcome"
    assert outcome_log["phase"] == "outcome"
    assert intent_log["correlation_id"] == outcome_log["correlation_id"]
    assert intent_log["trace_id"] == outcome_log["trace_id"]
    assert outcome_log["status"] == "ok"
    assert outcome_log["outcome"] == {"returned_count": 2}
    assert "user@example.org" not in log_stream.getvalue()
    assert "itchy throat" not in log_stream.getvalue()

    assert len(span_sink) == 2
    tool_span, agent_span = span_sink
    assert tool_span["name"] == "tool.search_safe_grocery_substitutes"
    assert agent_span["name"] == "agent.coordinator"
    assert tool_span["parent_span_id"] == agent_span["span_id"]
    assert tool_span["status"] == "OK"
    assert "user@example.org" not in json.dumps(tool_span)


def test_instrument_tool_call_records_exception_outcome_and_error_span() -> None:
    log_stream = io.StringIO()
    span_sink: list[dict] = []
    logger = configure_logging("INFO", logger_name="safebite.test.err", stream=log_stream)
    provider = configure_tracing(
        "safebite-test",
        span_exporter=JsonSpanExporter(sink=span_sink),
    )
    tracer = get_tracer("safebite.test.err", provider=provider)

    with pytest.raises(ValueError, match="boom"):
        with instrument_tool_call(
            "demo_failing_tool",
            intent="Exercise error path",
            arguments={},
            logger=logger,
            tracer=tracer,
        ):
            raise ValueError("boom")

    lines = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert lines[1]["status"] == "error"
    assert lines[1]["error_code"] == "UNHANDLED_EXCEPTION"
    assert span_sink[0]["status"] == "ERROR"


def test_no_bare_print_calls_in_src_package() -> None:
    src_dir = REPO_ROOT / "src" / "safebite"
    offenders: list[str] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"Bare print() calls found in src/: {offenders}"
