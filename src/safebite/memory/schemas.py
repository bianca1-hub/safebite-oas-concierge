"""Strict Pydantic v2 schemas for SafeBite persistence, compaction, and retrieval."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from safebite.schemas import PreparationState, StrictBaseModel


class KnowledgeDocType(StrEnum):
    """Document categories stored in SafeBite's local/Vertex retrieval index."""

    RECIPE = "recipe"
    OAS_RULE = "oas_rule"
    PREFERENCE_NOTE = "preference_note"


class SessionRecord(StrictBaseModel):
    """Serialized conversation session snapshot persisted in SQLite or Firestore."""

    app_name: str = Field(min_length=1, max_length=120)
    user_id: str = Field(min_length=1, max_length=120)
    session_id: str = Field(min_length=1, max_length=160)
    state: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class UserPreferenceRecord(StrictBaseModel):
    """Sanitized, PII-scrubbed long-term meal or shopping preference entry."""

    preference_id: str = Field(min_length=1, max_length=120)
    user_id: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=64)
    key: str = Field(min_length=1, max_length=120)
    value: str = Field(min_length=1, max_length=500)
    notes: str = Field(default="", max_length=1000)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source_session_id: str | None = Field(default=None, max_length=160)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class KnowledgeDocument(StrictBaseModel):
    """Indexed recipe, OAS cross-reactivity rule, or safe preference note."""

    doc_id: str = Field(min_length=1, max_length=120)
    doc_type: KnowledgeDocType
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=4000)
    tags: list[str] = Field(default_factory=list)
    ingredients: list[str] = Field(default_factory=list)
    pollen_triggers: list[str] = Field(default_factory=list)
    preparation_state: PreparationState | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalMatch(StrictBaseModel):
    """Single scored hit returned by SafeBite's knowledge retriever."""

    doc_id: str
    doc_type: KnowledgeDocType
    title: str
    snippet: str
    score: float = Field(ge=0.0)
    tags: list[str] = Field(default_factory=list)
    ingredients: list[str] = Field(default_factory=list)
    pollen_triggers: list[str] = Field(default_factory=list)
    preparation_state: PreparationState | None = None


class RetrievalResult(StrictBaseModel):
    """Structured search response from local or Vertex AI Search retrieval."""

    query: str
    backend: str
    matches: list[RetrievalMatch] = Field(default_factory=list)
    total_candidates: int = Field(default=0, ge=0)
    excluded_allergen_matches: int = Field(default=0, ge=0)


class CompactionSummary(StrictBaseModel):
    """Telemetry describing a sliding-window history compaction pass."""

    original_turn_count: int = Field(ge=0)
    retained_turn_count: int = Field(ge=0)
    compacted_turn_count: int = Field(ge=0)
    summary_text: str = ""
    estimated_tokens_before: int = Field(ge=0)
    estimated_tokens_after: int = Field(ge=0)
    preserved_tools: list[str] = Field(default_factory=list)
    compaction_applied: bool = False
