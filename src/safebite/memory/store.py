"""Persistent session, pantry, preference, and knowledge storage for SafeBite.

Provides an async SQLite backend (`aiosqlite`) for local/CI execution, a lazy
Google Cloud Firestore adapter behind the same `PersistentStateStore` protocol,
and an ADK `BaseSessionService` bridge so ADK `Runner` instances persist
sessions and state across restarts.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import aiosqlite
from google.adk.events import Event
from google.adk.sessions import BaseSessionService, Session
from google.adk.sessions.base_session_service import GetSessionConfig, ListSessionsResponse
from google.adk.sessions.state import State

from safebite.config import SafeBiteSettings, StorageBackend
from safebite.memory.schemas import (
    KnowledgeDocType,
    KnowledgeDocument,
    SessionRecord,
    UserPreferenceRecord,
)
from safebite.observability.redaction import PIIRedactionMiddleware
from safebite.tools.schemas import PantryItem

_HITL_EXEMPT_KEYS = frozenset(
    {
        "confirmation_token",
        "pending_confirmation_token",
        "hitl_confirmed_tokens",
        "hitl_pending_checkout",
        "hitl_pending_substitutions",
    }
)


def _scrub_state_for_storage(
    value: Any,
    redactor: PIIRedactionMiddleware,
    *,
    key_hint: str | None = None,
    known_names: Sequence[str] = (),
) -> Any:
    """Redact PII/PHI and secrets while preserving non-secret HITL state tokens."""
    normalized_key = key_hint.strip().lower() if key_hint else ""
    if normalized_key in _HITL_EXEMPT_KEYS:
        if isinstance(value, Mapping):
            return {
                str(k): _scrub_state_for_storage(
                    v, redactor, key_hint=str(k), known_names=known_names
                )
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [
                _scrub_state_for_storage(item, redactor, known_names=known_names) for item in value
            ]
        return value

    if isinstance(value, Mapping):
        return {
            str(k): _scrub_state_for_storage(
                v, redactor, key_hint=str(k), known_names=known_names
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _scrub_state_for_storage(item, redactor, known_names=known_names) for item in value
        ]
    return redactor.redact_value(value, key_hint=key_hint, known_names=known_names)


@runtime_checkable
class PersistentStateStore(Protocol):
    """Backend-agnostic async persistence protocol (SQLite or Cloud Firestore)."""

    async def initialize(self) -> None:
        """Prepare tables or client resources (idempotent)."""
        ...

    async def close(self) -> None:
        """Release open database connections or network clients."""
        ...

    async def save_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
        state: Mapping[str, Any],
        events: Sequence[Mapping[str, Any]] | None = None,
        *,
        known_names: Sequence[str] = (),
    ) -> SessionRecord:
        """Persist or update a session's state and serialized event history."""
        ...

    async def load_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Load a persisted session record, or ``None`` if absent."""
        ...

    async def list_sessions(
        self,
        app_name: str,
        user_id: str | None = None,
    ) -> list[SessionRecord]:
        """List persisted sessions for an app (optionally filtered by user)."""
        ...

    async def delete_session(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> None:
        """Delete a persisted session record if present."""
        ...

    async def save_user_state(
        self,
        app_name: str,
        user_id: str,
        state_delta: Mapping[str, Any],
        *,
        known_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Merge and persist user-scoped state across sessions."""
        ...

    async def load_user_state(self, app_name: str, user_id: str) -> dict[str, Any]:
        """Load persisted user-scoped state."""
        ...

    async def save_app_state(
        self,
        app_name: str,
        state_delta: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Merge and persist app-scoped state."""
        ...

    async def load_app_state(self, app_name: str) -> dict[str, Any]:
        """Load persisted app-scoped state."""
        ...

    async def save_pantry_items(self, user_id: str, items: Sequence[PantryItem]) -> None:
        """Replace a user's persisted pantry inventory snapshot."""
        ...

    async def upsert_pantry_item(self, user_id: str, item: PantryItem) -> None:
        """Insert or update a single pantry item for a user."""
        ...

    async def load_pantry_items(self, user_id: str) -> list[PantryItem]:
        """Load a user's persisted pantry items."""
        ...

    async def save_preference(
        self,
        preference: UserPreferenceRecord,
        *,
        known_names: Sequence[str] = (),
    ) -> UserPreferenceRecord:
        """Persist a PII-scrubbed long-term user meal/grocery preference."""
        ...

    async def list_preferences(
        self,
        user_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> list[UserPreferenceRecord]:
        """List persisted user preferences ordered most-recently updated first."""
        ...

    async def save_knowledge_document(self, doc: KnowledgeDocument) -> None:
        """Upsert a recipe, OAS rule, or safe preference note into storage."""
        ...

    async def list_knowledge_documents(
        self,
        *,
        doc_type: KnowledgeDocType | str | None = None,
    ) -> list[KnowledgeDocument]:
        """Return stored knowledge documents, optionally filtered by type."""
        ...


class SQLiteStateStore:
    """Async SQLite persistence store powered by ``aiosqlite`` for local/CI mode."""

    def __init__(
        self,
        db_path: Path | str = Path("data/safebite.sqlite3"),
        *,
        redactor: PIIRedactionMiddleware | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> SQLiteStateStore:
        await self.initialize()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _ensure_connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None  # noqa: S101
        return self._conn

    async def initialize(self) -> None:
        """Open the SQLite database lazily and create required tables."""
        async with self._lock:
            if self._conn is not None:
                return
            if not self._is_memory:
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self._db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON")
            if not self._is_memory:
                await conn.execute("PRAGMA journal_mode = WAL")

            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    app_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (app_name, user_id, session_id)
                );

                CREATE TABLE IF NOT EXISTS user_state (
                    app_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (app_name, user_id)
                );

                CREATE TABLE IF NOT EXISTS app_state (
                    app_name TEXT NOT NULL PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pantry_items (
                    user_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, item_id)
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    preference_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    pref_key TEXT NOT NULL,
                    pref_value TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source_session_id TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, preference_id)
                );

                CREATE INDEX IF NOT EXISTS idx_preferences_user_cat
                    ON preferences (user_id, category, updated_at DESC);

                CREATE TABLE IF NOT EXISTS knowledge_docs (
                    doc_id TEXT NOT NULL PRIMARY KEY,
                    doc_type TEXT NOT NULL,
                    doc_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_docs_type
                    ON knowledge_docs (doc_type);
                """
            )
            await conn.commit()
            self._conn = conn

    async def close(self) -> None:
        """Close the active SQLite connection cleanly."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    async def save_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
        state: Mapping[str, Any],
        events: Sequence[Mapping[str, Any]] | None = None,
        *,
        known_names: Sequence[str] = (),
    ) -> SessionRecord:
        conn = await self._ensure_connection()
        now = datetime.now(tz=UTC)
        clean_state = _scrub_state_for_storage(dict(state), self._redactor, known_names=known_names)
        clean_events = [
            _scrub_state_for_storage(dict(evt), self._redactor, known_names=known_names)
            for evt in (events or [])
        ]
        record = SessionRecord(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state=clean_state,
            events=clean_events,
            updated_at=now,
        )
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO sessions (
                    app_name, user_id, session_id, state_json, events_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(app_name, user_id, session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    events_json = excluded.events_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.app_name,
                    record.user_id,
                    record.session_id,
                    json.dumps(record.state, default=str),
                    json.dumps(record.events, default=str),
                    record.updated_at.isoformat(),
                ),
            )
            await conn.commit()
        return record

    async def load_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        conn = await self._ensure_connection()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT app_name, user_id, session_id, state_json, events_json, updated_at
                FROM sessions
                WHERE app_name = ? AND user_id = ? AND session_id = ?
                """,
                (app_name, user_id, session_id),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return SessionRecord(
            app_name=row["app_name"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            state=json.loads(row["state_json"]),
            events=json.loads(row["events_json"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    async def list_sessions(
        self,
        app_name: str,
        user_id: str | None = None,
    ) -> list[SessionRecord]:
        conn = await self._ensure_connection()
        async with self._lock:
            if user_id is not None:
                cursor = await conn.execute(
                    """
                    SELECT app_name, user_id, session_id, state_json, events_json, updated_at
                    FROM sessions
                    WHERE app_name = ? AND user_id = ?
                    ORDER BY updated_at DESC
                    """,
                    (app_name, user_id),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT app_name, user_id, session_id, state_json, events_json, updated_at
                    FROM sessions
                    WHERE app_name = ?
                    ORDER BY updated_at DESC
                    """,
                    (app_name,),
                )
            rows = await cursor.fetchall()
        return [
            SessionRecord(
                app_name=row["app_name"],
                user_id=row["user_id"],
                session_id=row["session_id"],
                state=json.loads(row["state_json"]),
                events=json.loads(row["events_json"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    async def delete_session(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> None:
        conn = await self._ensure_connection()
        async with self._lock:
            await conn.execute(
                """
                DELETE FROM sessions
                WHERE app_name = ? AND user_id = ? AND session_id = ?
                """,
                (app_name, user_id, session_id),
            )
            await conn.commit()

    async def save_user_state(
        self,
        app_name: str,
        user_id: str,
        state_delta: Mapping[str, Any],
        *,
        known_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        conn = await self._ensure_connection()
        now = datetime.now(tz=UTC).isoformat()
        clean_delta = _scrub_state_for_storage(
            dict(state_delta), self._redactor, known_names=known_names
        )
        async with self._lock:
            cursor = await conn.execute(
                "SELECT state_json FROM user_state WHERE app_name = ? AND user_id = ?",
                (app_name, user_id),
            )
            row = await cursor.fetchone()
            merged: dict[str, Any] = json.loads(row["state_json"]) if row is not None else {}
            merged.update(clean_delta)
            await conn.execute(
                """
                INSERT INTO user_state (app_name, user_id, state_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(app_name, user_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (app_name, user_id, json.dumps(merged, default=str), now),
            )
            await conn.commit()
        return merged

    async def load_user_state(self, app_name: str, user_id: str) -> dict[str, Any]:
        conn = await self._ensure_connection()
        async with self._lock:
            cursor = await conn.execute(
                "SELECT state_json FROM user_state WHERE app_name = ? AND user_id = ?",
                (app_name, user_id),
            )
            row = await cursor.fetchone()
        return json.loads(row["state_json"]) if row is not None else {}

    async def save_app_state(
        self,
        app_name: str,
        state_delta: Mapping[str, Any],
    ) -> dict[str, Any]:
        conn = await self._ensure_connection()
        now = datetime.now(tz=UTC).isoformat()
        clean_delta = _scrub_state_for_storage(dict(state_delta), self._redactor)
        async with self._lock:
            cursor = await conn.execute(
                "SELECT state_json FROM app_state WHERE app_name = ?",
                (app_name,),
            )
            row = await cursor.fetchone()
            merged: dict[str, Any] = json.loads(row["state_json"]) if row is not None else {}
            merged.update(clean_delta)
            await conn.execute(
                """
                INSERT INTO app_state (app_name, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(app_name) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (app_name, json.dumps(merged, default=str), now),
            )
            await conn.commit()
        return merged

    async def load_app_state(self, app_name: str) -> dict[str, Any]:
        conn = await self._ensure_connection()
        async with self._lock:
            cursor = await conn.execute(
                "SELECT state_json FROM app_state WHERE app_name = ?",
                (app_name,),
            )
            row = await cursor.fetchone()
        return json.loads(row["state_json"]) if row is not None else {}

    async def save_pantry_items(self, user_id: str, items: Sequence[PantryItem]) -> None:
        conn = await self._ensure_connection()
        now = datetime.now(tz=UTC).isoformat()
        validated_items = [PantryItem.model_validate(item) for item in items]
        async with self._lock:
            await conn.execute("DELETE FROM pantry_items WHERE user_id = ?", (user_id,))
            for item in validated_items:
                await conn.execute(
                    """
                    INSERT INTO pantry_items (user_id, item_id, item_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, item.item_id, item.model_dump_json(), now),
                )
            await conn.commit()

    async def upsert_pantry_item(self, user_id: str, item: PantryItem) -> None:
        conn = await self._ensure_connection()
        validated = PantryItem.model_validate(item)
        now = datetime.now(tz=UTC).isoformat()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO pantry_items (user_id, item_id, item_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, item_id) DO UPDATE SET
                    item_json = excluded.item_json,
                    updated_at = excluded.updated_at
                """,
                (user_id, validated.item_id, validated.model_dump_json(), now),
            )
            await conn.commit()

    async def load_pantry_items(self, user_id: str) -> list[PantryItem]:
        conn = await self._ensure_connection()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT item_json FROM pantry_items
                WHERE user_id = ?
                ORDER BY item_id ASC
                """,
                (user_id,),
            )
            rows = await cursor.fetchall()
        return [PantryItem.model_validate_json(row["item_json"]) for row in rows]

    async def save_preference(
        self,
        preference: UserPreferenceRecord,
        *,
        known_names: Sequence[str] = (),
    ) -> UserPreferenceRecord:
        conn = await self._ensure_connection()
        scrubbed = UserPreferenceRecord(
            preference_id=preference.preference_id,
            user_id=preference.user_id,
            category=self._redactor.redact_text(preference.category, known_names=known_names),
            key=self._redactor.redact_text(preference.key, known_names=known_names),
            value=self._redactor.redact_text(preference.value, known_names=known_names),
            notes=self._redactor.redact_text(preference.notes, known_names=known_names),
            confidence=preference.confidence,
            source_session_id=preference.source_session_id,
            updated_at=preference.updated_at,
        )
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO preferences (
                    preference_id, user_id, category, pref_key, pref_value,
                    notes, confidence, source_session_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, preference_id) DO UPDATE SET
                    category = excluded.category,
                    pref_key = excluded.pref_key,
                    pref_value = excluded.pref_value,
                    notes = excluded.notes,
                    confidence = excluded.confidence,
                    source_session_id = excluded.source_session_id,
                    updated_at = excluded.updated_at
                """,
                (
                    scrubbed.preference_id,
                    scrubbed.user_id,
                    scrubbed.category,
                    scrubbed.key,
                    scrubbed.value,
                    scrubbed.notes,
                    scrubbed.confidence,
                    scrubbed.source_session_id,
                    scrubbed.updated_at.isoformat(),
                ),
            )
            await conn.commit()
        return scrubbed

    async def list_preferences(
        self,
        user_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> list[UserPreferenceRecord]:
        conn = await self._ensure_connection()
        safe_limit = max(1, min(limit, 500))
        async with self._lock:
            if category is not None:
                cursor = await conn.execute(
                    """
                    SELECT preference_id, user_id, category, pref_key, pref_value,
                           notes, confidence, source_session_id, updated_at
                    FROM preferences
                    WHERE user_id = ? AND category = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, category, safe_limit),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT preference_id, user_id, category, pref_key, pref_value,
                           notes, confidence, source_session_id, updated_at
                    FROM preferences
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, safe_limit),
                )
            rows = await cursor.fetchall()
        return [
            UserPreferenceRecord(
                preference_id=row["preference_id"],
                user_id=row["user_id"],
                category=row["category"],
                key=row["pref_key"],
                value=row["pref_value"],
                notes=row["notes"],
                confidence=float(row["confidence"]),
                source_session_id=row["source_session_id"],
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    async def save_knowledge_document(self, doc: KnowledgeDocument) -> None:
        conn = await self._ensure_connection()
        validated = KnowledgeDocument.model_validate(doc)
        now = datetime.now(tz=UTC).isoformat()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO knowledge_docs (doc_id, doc_type, doc_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    doc_type = excluded.doc_type,
                    doc_json = excluded.doc_json,
                    updated_at = excluded.updated_at
                """,
                (validated.doc_id, validated.doc_type.value, validated.model_dump_json(), now),
            )
            await conn.commit()

    async def list_knowledge_documents(
        self,
        *,
        doc_type: KnowledgeDocType | str | None = None,
    ) -> list[KnowledgeDocument]:
        conn = await self._ensure_connection()
        async with self._lock:
            if doc_type is not None:
                type_val = (
                    doc_type.value if isinstance(doc_type, KnowledgeDocType) else str(doc_type)
                )
                cursor = await conn.execute(
                    """
                    SELECT doc_json FROM knowledge_docs
                    WHERE doc_type = ?
                    ORDER BY doc_id ASC
                    """,
                    (type_val,),
                )
            else:
                cursor = await conn.execute(
                    "SELECT doc_json FROM knowledge_docs ORDER BY doc_id ASC"
                )
            rows = await cursor.fetchall()
        return [KnowledgeDocument.model_validate_json(row["doc_json"]) for row in rows]


class FirestoreStateStore:
    """Lazy Google Cloud Firestore adapter implementing ``PersistentStateStore``.

    Imports ``google.cloud.firestore`` lazily only when a real GCP client is
    requested, allowing offline tests to inject a lightweight fake client.
    """

    def __init__(
        self,
        *,
        project_id: str | None = None,
        database: str = "(default)",
        collection_prefix: str = "safebite",
        client: Any | None = None,
        redactor: PIIRedactionMiddleware | None = None,
    ) -> None:
        self._project_id = project_id
        self._database = database
        self._prefix = collection_prefix.strip("_") or "safebite"
        self._client = client
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import firestore  # type: ignore[import-untyped]

            self._client = firestore.AsyncClient(
                project=self._project_id,
                database=self._database,
            )
        return self._client

    def _col(self, suffix: str) -> Any:
        return self._get_client().collection(f"{self._prefix}_{suffix}")

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            result = self._client.close()
            if asyncio.iscoroutine(result):
                await result

    @staticmethod
    def _session_doc_id(app_name: str, user_id: str, session_id: str) -> str:
        return f"{app_name}__{user_id}__{session_id}"

    async def save_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
        state: Mapping[str, Any],
        events: Sequence[Mapping[str, Any]] | None = None,
        *,
        known_names: Sequence[str] = (),
    ) -> SessionRecord:
        clean_state = _scrub_state_for_storage(dict(state), self._redactor, known_names=known_names)
        clean_events = [
            _scrub_state_for_storage(dict(evt), self._redactor, known_names=known_names)
            for evt in (events or [])
        ]
        record = SessionRecord(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state=clean_state,
            events=clean_events,
            updated_at=datetime.now(tz=UTC),
        )
        doc_id = self._session_doc_id(app_name, user_id, session_id)
        await self._col("sessions").document(doc_id).set(record.model_dump(mode="json"))
        return record

    async def load_session_state(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        doc_id = self._session_doc_id(app_name, user_id, session_id)
        snap = await self._col("sessions").document(doc_id).get()
        if not getattr(snap, "exists", False):
            return None
        return SessionRecord.model_validate(snap.to_dict())

    async def list_sessions(
        self,
        app_name: str,
        user_id: str | None = None,
    ) -> list[SessionRecord]:
        results: list[SessionRecord] = []
        async for snap in self._col("sessions").stream():
            data = snap.to_dict()
            if not isinstance(data, dict):
                continue
            if data.get("app_name") != app_name:
                continue
            if user_id is not None and data.get("user_id") != user_id:
                continue
            results.append(SessionRecord.model_validate(data))
        results.sort(key=lambda r: r.updated_at, reverse=True)
        return results

    async def delete_session(
        self,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> None:
        doc_id = self._session_doc_id(app_name, user_id, session_id)
        await self._col("sessions").document(doc_id).delete()

    async def save_user_state(
        self,
        app_name: str,
        user_id: str,
        state_delta: Mapping[str, Any],
        *,
        known_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        doc_ref = self._col("user_state").document(f"{app_name}__{user_id}")
        snap = await doc_ref.get()
        merged: dict[str, Any] = dict(snap.to_dict().get("state", {})) if snap.exists else {}
        merged.update(
            _scrub_state_for_storage(dict(state_delta), self._redactor, known_names=known_names)
        )
        await doc_ref.set({"state": merged, "updated_at": datetime.now(tz=UTC).isoformat()})
        return merged

    async def load_user_state(self, app_name: str, user_id: str) -> dict[str, Any]:
        snap = await self._col("user_state").document(f"{app_name}__{user_id}").get()
        if not getattr(snap, "exists", False):
            return {}
        data = snap.to_dict() or {}
        return dict(data.get("state", {}))

    async def save_app_state(
        self,
        app_name: str,
        state_delta: Mapping[str, Any],
    ) -> dict[str, Any]:
        doc_ref = self._col("app_state").document(app_name)
        snap = await doc_ref.get()
        merged: dict[str, Any] = dict(snap.to_dict().get("state", {})) if snap.exists else {}
        merged.update(_scrub_state_for_storage(dict(state_delta), self._redactor))
        await doc_ref.set({"state": merged, "updated_at": datetime.now(tz=UTC).isoformat()})
        return merged

    async def load_app_state(self, app_name: str) -> dict[str, Any]:
        snap = await self._col("app_state").document(app_name).get()
        if not getattr(snap, "exists", False):
            return {}
        data = snap.to_dict() or {}
        return dict(data.get("state", {}))

    async def save_pantry_items(self, user_id: str, items: Sequence[PantryItem]) -> None:
        validated = [PantryItem.model_validate(item).model_dump(mode="json") for item in items]
        await (
            self._col("pantries")
            .document(user_id)
            .set({"items": validated, "updated_at": datetime.now(tz=UTC).isoformat()})
        )

    async def upsert_pantry_item(self, user_id: str, item: PantryItem) -> None:
        current = await self.load_pantry_items(user_id)
        by_id = {existing.item_id: existing for existing in current}
        validated = PantryItem.model_validate(item)
        by_id[validated.item_id] = validated
        await self.save_pantry_items(user_id, list(by_id.values()))

    async def load_pantry_items(self, user_id: str) -> list[PantryItem]:
        snap = await self._col("pantries").document(user_id).get()
        if not getattr(snap, "exists", False):
            return []
        data = snap.to_dict() or {}
        return [PantryItem.model_validate(raw) for raw in data.get("items", [])]

    async def save_preference(
        self,
        preference: UserPreferenceRecord,
        *,
        known_names: Sequence[str] = (),
    ) -> UserPreferenceRecord:
        scrubbed = UserPreferenceRecord(
            preference_id=preference.preference_id,
            user_id=preference.user_id,
            category=self._redactor.redact_text(preference.category, known_names=known_names),
            key=self._redactor.redact_text(preference.key, known_names=known_names),
            value=self._redactor.redact_text(preference.value, known_names=known_names),
            notes=self._redactor.redact_text(preference.notes, known_names=known_names),
            confidence=preference.confidence,
            source_session_id=preference.source_session_id,
            updated_at=preference.updated_at,
        )
        doc_id = f"{scrubbed.user_id}__{scrubbed.preference_id}"
        await self._col("preferences").document(doc_id).set(scrubbed.model_dump(mode="json"))
        return scrubbed

    async def list_preferences(
        self,
        user_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> list[UserPreferenceRecord]:
        records: list[UserPreferenceRecord] = []
        async for snap in self._col("preferences").stream():
            data = snap.to_dict()
            if not isinstance(data, dict) or data.get("user_id") != user_id:
                continue
            if category is not None and data.get("category") != category:
                continue
            records.append(UserPreferenceRecord.model_validate(data))
        records.sort(key=lambda r: r.updated_at, reverse=True)
        return records[: max(1, limit)]

    async def save_knowledge_document(self, doc: KnowledgeDocument) -> None:
        validated = KnowledgeDocument.model_validate(doc)
        await (
            self._col("knowledge")
            .document(validated.doc_id)
            .set(validated.model_dump(mode="json"))
        )

    async def list_knowledge_documents(
        self,
        *,
        doc_type: KnowledgeDocType | str | None = None,
    ) -> list[KnowledgeDocument]:
        wanted = doc_type.value if isinstance(doc_type, KnowledgeDocType) else doc_type
        docs: list[KnowledgeDocument] = []
        async for snap in self._col("knowledge").stream():
            data = snap.to_dict()
            if not isinstance(data, dict):
                continue
            if wanted is not None and data.get("doc_type") != wanted:
                continue
            docs.append(KnowledgeDocument.model_validate(data))
        docs.sort(key=lambda d: d.doc_id)
        return docs


def create_state_store(
    settings: SafeBiteSettings,
    *,
    redactor: PIIRedactionMiddleware | None = None,
    firestore_client: Any | None = None,
) -> PersistentStateStore:
    """Instantiate the configured persistence backend (SQLite or Firestore)."""
    effective_redactor = (
        redactor
        if redactor is not None
        else PIIRedactionMiddleware(
            enable_cloud_dlp=settings.enable_cloud_dlp,
            project_id=settings.google_cloud_project,
            dlp_location=settings.dlp_location,
        )
    )
    if settings.storage_backend == StorageBackend.FIRESTORE:
        return FirestoreStateStore(
            project_id=settings.google_cloud_project,
            database=settings.firestore_database,
            client=firestore_client,
            redactor=effective_redactor,
        )
    return SQLiteStateStore(
        db_path=settings.sqlite_db_path,
        redactor=effective_redactor,
    )


class PersistentADKSessionService(BaseSessionService):
    """ADK ``BaseSessionService`` backed by SafeBite's ``PersistentStateStore``.

    Persists session events, session state, user-scoped (``user:``) state, and
    app-scoped (``app:``) state to SQLite or Firestore while skipping transient
    ``temp:`` keys.
    """

    def __init__(self, store: PersistentStateStore) -> None:
        super().__init__()
        self._store = store

    @staticmethod
    def _split_state(
        state: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        app_delta: dict[str, Any] = {}
        user_delta: dict[str, Any] = {}
        session_delta: dict[str, Any] = {}
        for key, value in (state or {}).items():
            if key.startswith(State.APP_PREFIX):
                app_delta[key.removeprefix(State.APP_PREFIX)] = value
            elif key.startswith(State.USER_PREFIX):
                user_delta[key.removeprefix(State.USER_PREFIX)] = value
            elif not key.startswith(State.TEMP_PREFIX):
                session_delta[key] = value
        return app_delta, user_delta, session_delta

    @staticmethod
    def _merge_state(
        session_state: Mapping[str, Any],
        user_state: Mapping[str, Any],
        app_state: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged = dict(session_state)
        for key, value in app_state.items():
            merged[f"{State.APP_PREFIX}{key}"] = value
        for key, value in user_state.items():
            merged[f"{State.USER_PREFIX}{key}"] = value
        return merged

    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Session:
        await self._store.initialize()
        sid = session_id.strip() if session_id and session_id.strip() else uuid.uuid4().hex
        app_delta, user_delta, session_state = self._split_state(state)

        app_state = (
            await self._store.save_app_state(app_name, app_delta)
            if app_delta
            else await self._store.load_app_state(app_name)
        )
        user_state = (
            await self._store.save_user_state(app_name, user_id, user_delta)
            if user_delta
            else await self._store.load_user_state(app_name, user_id)
        )
        record = await self._store.save_session_state(
            app_name=app_name,
            user_id=user_id,
            session_id=sid,
            state=session_state,
            events=[],
        )
        return Session(
            id=record.session_id,
            app_name=record.app_name,
            user_id=record.user_id,
            state=self._merge_state(record.state, user_state, app_state),
            events=[],
            last_update_time=record.updated_at.timestamp(),
        )

    async def get_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        await self._store.initialize()
        record = await self._store.load_session_state(app_name, user_id, session_id)
        if record is None:
            return None

        app_state = await self._store.load_app_state(app_name)
        user_state = await self._store.load_user_state(app_name, user_id)
        events = [Event.model_validate(raw) for raw in record.events]

        if config is not None:
            if config.after_timestamp is not None:
                events = [e for e in events if e.timestamp >= config.after_timestamp]
            if config.num_recent_events is not None:
                events = events[-config.num_recent_events :] if config.num_recent_events > 0 else []

        return Session(
            id=record.session_id,
            app_name=record.app_name,
            user_id=record.user_id,
            state=self._merge_state(record.state, user_state, app_state),
            events=events,
            last_update_time=record.updated_at.timestamp(),
        )

    async def list_sessions(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
    ) -> ListSessionsResponse:
        await self._store.initialize()
        records = await self._store.list_sessions(app_name, user_id=user_id)
        sessions = [
            Session(
                id=r.session_id,
                app_name=r.app_name,
                user_id=r.user_id,
                state=dict(r.state),
                events=[],
                last_update_time=r.updated_at.timestamp(),
            )
            for r in records
        ]
        return ListSessionsResponse(sessions=sessions)

    async def delete_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> None:
        await self._store.initialize()
        await self._store.delete_session(app_name, user_id, session_id)

    async def get_user_state(self, *, app_name: str, user_id: str) -> dict[str, Any]:
        await self._store.initialize()
        return await self._store.load_user_state(app_name, user_id)

    async def append_event(self, session: Session, event: Event) -> Event:
        if event.partial:
            return event

        await self._store.initialize()
        event = await super().append_event(session=session, event=event)
        session.last_update_time = event.timestamp

        app_delta: dict[str, Any] = {}
        user_delta: dict[str, Any] = {}
        session_delta: dict[str, Any] = {}
        if event.actions and event.actions.state_delta:
            app_delta, user_delta, session_delta = self._split_state(event.actions.state_delta)
            if app_delta:
                await self._store.save_app_state(session.app_name, app_delta)
            if user_delta:
                await self._store.save_user_state(session.app_name, session.user_id, user_delta)

        # Persist only session-scoped keys in sessions table (app/user live in dedicated tables).
        _, _, clean_session_state = self._split_state(session.state)
        clean_session_state.update(session_delta)

        serialized_events = [
            evt.model_dump(mode="json", exclude_none=True) for evt in session.events
        ]
        await self._store.save_session_state(
            app_name=session.app_name,
            user_id=session.user_id,
            session_id=session.id,
            state=clean_session_state,
            events=serialized_events,
        )
        return event
