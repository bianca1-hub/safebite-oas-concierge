"""Background async preference consolidation with mandatory PII/PHI scrubbing.

Schedules long-term meal preference consolidation via ``asyncio.create_task`` so
user responses are never blocked, scrubs every note through
``PIIRedactionMiddleware`` BEFORE writing to persistent storage, and provides
deterministic ``drain()`` and ``shutdown()`` hooks so tests never leak tasks.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from safebite.memory.schemas import (
    KnowledgeDocType,
    KnowledgeDocument,
    UserPreferenceRecord,
)
from safebite.memory.store import PersistentStateStore
from safebite.observability.logging import get_logger
from safebite.observability.redaction import PIIRedactionMiddleware
from safebite.tools.sanitization import sanitize_external_text


def _infer_preference_category(note: str) -> str:
    lowered = note.lower()
    if any(tok in lowered for tok in ("dislike", "hate", "avoid", "no ", "never ")):
        return "disliked_ingredient"
    if any(tok in lowered for tok in ("cooked", "baked", "roasted", "steamed", "pasteurized")):
        return "cooked_produce_tolerance"
    if any(tok in lowered for tok in ("budget", "$", "usd", "cheap", "affordable")):
        return "budget_preference"
    if any(tok in lowered for tok in ("minute", "min", "quick", "fast", "sheet pan", "meal prep")):
        return "cooking_style"
    if any(tok in lowered for tok in ("love", "like", "prefer", "favorite", "enjoy")):
        return "liked_meal"
    return "general_preference"


def _stable_pref_id(user_id: str, category: str, key: str) -> str:
    digest = hashlib.sha256(f"{user_id}:{category}:{key}".encode()).hexdigest()[:14]
    return f"pref_{digest}"


class AsyncPreferenceConsolidator:
    """Non-blocking background preference consolidator with clean task lifecycle."""

    def __init__(
        self,
        store: PersistentStateStore,
        *,
        redactor: PIIRedactionMiddleware | None = None,
        logger: logging.Logger | None = None,
        index_in_knowledge_store: bool = True,
    ) -> None:
        self._store = store
        self._redactor = redactor if redactor is not None else PIIRedactionMiddleware()
        self._logger = logger if logger is not None else get_logger("safebite.memory.consolidation")
        self._index_in_knowledge_store = index_in_knowledge_store
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closing = False
        self._completed_count = 0
        self._failed_count = 0

    @property
    def pending_count(self) -> int:
        """Return the number of currently in-flight background consolidation tasks."""
        return len(self._tasks)

    @property
    def completed_count(self) -> int:
        """Total number of background consolidation tasks completed successfully."""
        return self._completed_count

    @property
    def failed_count(self) -> int:
        """Total number of background consolidation tasks that failed."""
        return self._failed_count

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._failed_count += 1
            self._logger.error(
                "Background preference consolidation failed",
                extra={
                    "event": "preference_consolidation_failed",
                    "event_data": {"error_type": type(exc).__name__},
                },
            )
        else:
            self._completed_count += 1

    def schedule_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        raw_notes: Sequence[str] = (),
        extracted_preferences: Mapping[str, Any] | None = None,
        known_names: Sequence[str] = (),
    ) -> asyncio.Task[list[UserPreferenceRecord]]:
        """Spawn a non-blocking background task to scrub and persist preferences.

        Args:
            user_id: Stable synthetic user/profile identifier.
            session_id: Source conversation session ID.
            raw_notes: Free-text user preference notes to scrub and consolidate.
            extracted_preferences: Optional structured ``{key: value}`` preferences.
            known_names: Optional persona/user names to redact prior to storage.

        Returns:
            The scheduled ``asyncio.Task`` producing persisted ``UserPreferenceRecord``s.

        Raises:
            RuntimeError: If ``shutdown()`` has already been called.
        """
        if self._closing:
            raise RuntimeError("Cannot schedule consolidation after shutdown() has been initiated.")

        task: asyncio.Task[list[UserPreferenceRecord]] = asyncio.create_task(
            self._consolidate(
                user_id=user_id,
                session_id=session_id,
                raw_notes=tuple(raw_notes),
                extracted_preferences=dict(extracted_preferences or {}),
                known_names=tuple(known_names),
            ),
            name=f"safebite-pref-consolidate-{session_id[:16]}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    async def _consolidate(
        self,
        *,
        user_id: str,
        session_id: str,
        raw_notes: Sequence[str],
        extracted_preferences: Mapping[str, Any],
        known_names: Sequence[str],
    ) -> list[UserPreferenceRecord]:
        await self._store.initialize()
        now = datetime.now(tz=UTC)
        persisted: list[UserPreferenceRecord] = []

        for raw_note in raw_notes:
            text = str(raw_note or "").strip()
            if not text:
                continue
            # Mandatory PII/PHI redaction BEFORE prompt-injection cleanup & storage write.
            redacted = self._redactor.redact_text(text, known_names=known_names)
            sanitized = sanitize_external_text(redacted, max_length=500).text
            if not sanitized:
                continue

            category = _infer_preference_category(sanitized)
            key = f"note_{hashlib.sha256(sanitized.lower().encode()).hexdigest()[:10]}"
            record = UserPreferenceRecord(
                preference_id=_stable_pref_id(user_id, category, key),
                user_id=user_id,
                category=category,
                key=key,
                value=sanitized,
                notes=sanitized,
                confidence=0.85,
                source_session_id=session_id,
                updated_at=now,
            )
            saved = await self._store.save_preference(record, known_names=known_names)
            persisted.append(saved)

            if self._index_in_knowledge_store:
                await self._store.save_knowledge_document(
                    KnowledgeDocument(
                        doc_id=f"prefdoc_{saved.preference_id}",
                        doc_type=KnowledgeDocType.PREFERENCE_NOTE,
                        title=f"User Preference ({saved.category})",
                        content=saved.value,
                        tags=["preference", saved.category, user_id],
                    )
                )

        for raw_key, raw_val in extracted_preferences.items():
            clean_key = sanitize_external_text(
                self._redactor.redact_text(str(raw_key), known_names=known_names),
                max_length=120,
            ).text
            clean_val = sanitize_external_text(
                self._redactor.redact_text(str(raw_val), known_names=known_names),
                max_length=500,
            ).text
            if not clean_key or not clean_val:
                continue

            category = _infer_preference_category(f"{clean_key} {clean_val}")
            record = UserPreferenceRecord(
                preference_id=_stable_pref_id(user_id, category, clean_key.lower()),
                user_id=user_id,
                category=category,
                key=clean_key,
                value=clean_val,
                notes=f"{clean_key}: {clean_val}",
                confidence=0.9,
                source_session_id=session_id,
                updated_at=now,
            )
            saved = await self._store.save_preference(record, known_names=known_names)
            persisted.append(saved)

        self._logger.info(
            "Consolidated user meal preferences asynchronously",
            extra={
                "event": "preference_consolidation_completed",
                "known_names": tuple(known_names),
                "event_data": {
                    "user_id": user_id,
                    "session_id": session_id,
                    "persisted_count": len(persisted),
                },
            },
        )
        return persisted

    async def drain(self, timeout: float | None = 5.0) -> int:
        """Await all currently scheduled background tasks until completion."""
        if not self._tasks:
            return 0
        pending = list(self._tasks)
        done, still_pending = await asyncio.wait(pending, timeout=timeout)
        if still_pending:
            raise TimeoutError(
                f"Timed out waiting for {len(still_pending)} background consolidation task(s)."
            )
        return len(done)

    async def shutdown(self, *, drain_first: bool = True, timeout: float = 5.0) -> None:
        """Gracefully drain or cancel all background tasks so zero tasks leak."""
        self._closing = True
        if not self._tasks:
            return
        if drain_first:
            try:
                await self.drain(timeout=timeout)
                return
            except TimeoutError:
                pass

        remaining = list(self._tasks)
        for task in remaining:
            task.cancel()
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)
        self._tasks.clear()
