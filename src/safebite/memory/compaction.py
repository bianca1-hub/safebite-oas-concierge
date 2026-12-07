"""Sliding-window & summarization history compaction compatible with ADK 2.15.1.

Prevents context bloat across multi-turn SafeBite conversations while preserving
critical allergen verdicts, elevated pollen context, tool call names, and HITL
confirmation state. All compacted summaries pass through ``PIIRedactionMiddleware``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.events import Event, EventActions
from google.adk.events.event_actions import EventCompaction
from google.genai import types as genai_types

from safebite.memory.schemas import CompactionSummary
from safebite.observability.redaction import PIIRedactionMiddleware

_SAFETY_KEYWORDS = (
    "allergen",
    "peanut",
    "shellfish",
    "birch",
    "ragweed",
    "pollen",
    "oas",
    "cooked",
    "hitl",
    "confirm",
    "budget",
    "blocked",
    "substitute",
    "sb-",
)


def estimate_token_count(text: str) -> int:
    """Estimate LLM token count conservatively (~4 characters per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _extract_event_text_and_tools(event: Event) -> tuple[str, list[str]]:
    """Extract readable text and tool names from a single ADK ``Event``."""
    parts_text: list[str] = []
    tool_names: list[str] = []

    compaction = event.actions.compaction if event.actions else None
    content = (
        compaction.compacted_content
        if compaction is not None and compaction.compacted_content is not None
        else event.content
    )

    if content and content.parts:
        for part in content.parts:
            if getattr(part, "text", None):
                parts_text.append(str(part.text).strip())
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None and getattr(fn_call, "name", None):
                name = str(fn_call.name)
                if name not in tool_names:
                    tool_names.append(name)
            fn_resp = getattr(part, "function_response", None)
            if fn_resp is not None and getattr(fn_resp, "name", None):
                name = str(fn_resp.name)
                if name not in tool_names:
                    tool_names.append(name)

    return " ".join(p for p in parts_text if p), tool_names


class SlidingWindowHistoryCompactor:
    """Deterministic sliding-window + extractive summarizer for chat histories.

    Retains the most recent ``retain_recent_turns`` messages verbatim and
    compacts older turns into a single PII-scrubbed summary message whenever
    the turn count or estimated token count exceeds configured thresholds.
    """

    def __init__(
        self,
        *,
        max_turns_before_compaction: int = 8,
        retain_recent_turns: int = 4,
        token_threshold: int = 2400,
        max_summary_chars: int = 1200,
        redactor: PIIRedactionMiddleware | None = None,
    ) -> None:
        if retain_recent_turns < 1:
            raise ValueError("retain_recent_turns must be >= 1")
        if max_turns_before_compaction <= retain_recent_turns:
            raise ValueError("max_turns_before_compaction must exceed retain_recent_turns")
        self._max_turns = max_turns_before_compaction
        self._retain_recent = retain_recent_turns
        self._token_threshold = token_threshold
        self._max_summary_chars = max_summary_chars
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()

    def compact_turns(
        self,
        turns: Sequence[dict[str, Any]],
        *,
        known_names: Sequence[str] = (),
    ) -> tuple[list[dict[str, Any]], CompactionSummary]:
        """Compact a sequence of ``{"role", "content", "tools"?}`` chat turns.

        Args:
            turns: Chronological list of conversation turn dicts.
            known_names: Optional persona/user names to scrub from summaries.

        Returns:
            Tuple of ``(compacted_turns, CompactionSummary)``.
        """
        turn_list = [dict(t) for t in turns]
        total_before = sum(estimate_token_count(str(t.get("content", ""))) for t in turn_list)

        needs_compaction = len(turn_list) > self._max_turns or (
            total_before >= self._token_threshold and len(turn_list) > self._retain_recent
        )
        if not needs_compaction:
            return turn_list, CompactionSummary(
                original_turn_count=len(turn_list),
                retained_turn_count=len(turn_list),
                compacted_turn_count=0,
                summary_text="",
                estimated_tokens_before=total_before,
                estimated_tokens_after=total_before,
                preserved_tools=[],
                compaction_applied=False,
            )

        older = turn_list[: -self._retain_recent]
        recent = turn_list[-self._retain_recent :]

        summary_text, preserved_tools = self._summarize_turn_slice(older, known_names=known_names)
        summary_turn: dict[str, Any] = {
            "role": "system",
            "content": summary_text,
            "is_compacted_summary": True,
            "compacted_turn_count": len(older),
            "preserved_tools": preserved_tools,
        }
        compacted_turns = [summary_turn, *recent]
        total_after = sum(estimate_token_count(str(t.get("content", ""))) for t in compacted_turns)

        return compacted_turns, CompactionSummary(
            original_turn_count=len(turn_list),
            retained_turn_count=len(recent),
            compacted_turn_count=len(older),
            summary_text=summary_text,
            estimated_tokens_before=total_before,
            estimated_tokens_after=total_after,
            preserved_tools=preserved_tools,
            compaction_applied=True,
        )

    def _summarize_turn_slice(
        self,
        turns: Sequence[dict[str, Any]],
        *,
        known_names: Sequence[str] = (),
    ) -> tuple[str, list[str]]:
        preserved_tools: list[str] = []
        prioritized_notes: list[str] = []
        general_notes: list[str] = []

        for turn in turns:
            role = str(turn.get("role", "user")).strip().lower()
            raw_text = str(turn.get("content", "")).strip()
            for tool in turn.get("tools", ()) or ():
                tool_name = str(tool).strip()
                if tool_name and tool_name not in preserved_tools:
                    preserved_tools.append(tool_name)

            if not raw_text:
                continue
            scrubbed = self._redactor.redact_text(raw_text, known_names=known_names)
            clipped = scrubbed[:180].rstrip() + ("..." if len(scrubbed) > 180 else "")
            entry = f"- [{role}] {clipped}"
            lowered = scrubbed.lower()
            if any(kw in lowered for kw in _SAFETY_KEYWORDS):
                prioritized_notes.append(entry)
            else:
                general_notes.append(entry)

        lines: list[str] = [f"[Compacted conversation history: {len(turns)} earlier turn(s)]"]
        if preserved_tools:
            lines.append(f"Tools previously invoked: {', '.join(preserved_tools)}")

        selected = [*prioritized_notes, *general_notes]
        current_len = sum(len(line) + 1 for line in lines)
        for line in selected:
            if current_len + len(line) + 1 > self._max_summary_chars:
                break
            lines.append(line)
            current_len += len(line) + 1

        return "\n".join(lines), preserved_tools


class SafeBiteEventsSummarizer(BaseEventsSummarizer):
    """ADK ``BaseEventsSummarizer`` producing PII-scrubbed ``EventCompaction`` events.

    Operates deterministically offline (zero extra LLM cost and fully unit-testable),
    preserving allergen/OAS safety facts and invoked tool names. Compatible with
    ``google.adk.apps.app.EventsCompactionConfig``.
    """

    def __init__(
        self,
        *,
        max_summary_chars: int = 1600,
        redactor: PIIRedactionMiddleware | None = None,
        known_names: Sequence[str] = (),
    ) -> None:
        self._max_summary_chars = max_summary_chars
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()
        self._known_names = tuple(known_names)

    async def maybe_summarize_events(self, *, events: list[Event]) -> Event | None:
        """Compact a slice of ADK ``Event`` objects into one ``EventCompaction`` event."""
        if not events:
            return None

        turns: list[dict[str, Any]] = []
        for evt in events:
            text, tools = _extract_event_text_and_tools(evt)
            if not text and not tools:
                continue
            turns.append(
                {
                    "role": evt.author or "agent",
                    "content": text or f"Invoked tools: {', '.join(tools)}",
                    "tools": tools,
                }
            )

        if not turns:
            return None

        compactor = SlidingWindowHistoryCompactor(
            max_turns_before_compaction=max(2, len(turns) + 1),
            retain_recent_turns=1,
            max_summary_chars=self._max_summary_chars,
            redactor=self._redactor,
        )
        summary_text, _ = compactor._summarize_turn_slice(turns, known_names=self._known_names)

        compacted_content = genai_types.Content(
            role="model",
            parts=[genai_types.Part.from_text(text=summary_text)],
        )
        compaction = EventCompaction(
            start_timestamp=events[0].timestamp,
            end_timestamp=events[-1].timestamp,
            compacted_content=compacted_content,
        )
        return Event(
            author="user",
            actions=EventActions(compaction=compaction),
            invocation_id=Event.new_id(),
        )


def build_adk_compaction_config(
    *,
    compaction_interval: int = 6,
    overlap_size: int = 2,
    token_threshold: int | None = 16000,
    event_retention_size: int | None = 6,
    redactor: PIIRedactionMiddleware | None = None,
    known_names: Sequence[str] = (),
) -> EventsCompactionConfig:
    """Build a validated ADK 2.15.1 ``EventsCompactionConfig`` for SafeBite ``App``.

    Supports both sliding-window (``compaction_interval`` + ``overlap_size``) and
    token-threshold (``token_threshold`` + ``event_retention_size``) triggers
    paired with ``SafeBiteEventsSummarizer``.
    """
    summarizer = SafeBiteEventsSummarizer(redactor=redactor, known_names=known_names)
    return EventsCompactionConfig(
        summarizer=summarizer,
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
        token_threshold=token_threshold,
        event_retention_size=event_retention_size,
    )
