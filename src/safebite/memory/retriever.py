"""Lightweight recipe & OAS cross-reactivity retriever with optional Vertex AI Search.

Backed by SafeBite's local ``PersistentStateStore`` (SQLite or Firestore) for
deterministic offline/CI operation, with an optional lazy Vertex AI Search
(Discovery Engine) adapter behind the same ``KnowledgeRetriever`` protocol.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from safebite.memory.schemas import (
    KnowledgeDocType,
    KnowledgeDocument,
    RetrievalMatch,
    RetrievalResult,
)
from safebite.memory.store import PersistentStateStore
from safebite.observability.logging import get_logger
from safebite.schemas import PreparationState, UserAllergyProfile
from safebite.tools.sanitization import sanitize_external_text

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


def _tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOP_WORDS and len(tok) > 1
    ]


def _matches_excluded_allergen(doc: KnowledgeDocument, excluded_allergens: Sequence[str]) -> bool:
    if not excluded_allergens:
        return False
    haystack = " ".join([doc.title, doc.content, *doc.ingredients, *doc.tags]).lower()
    for allergen in excluded_allergens:
        cleaned = allergen.strip().lower()
        if not cleaned:
            continue
        if re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)(?!\s+free\b)", haystack):
            return True
    return False


DEFAULT_LOW_OAS_RECIPES: tuple[KnowledgeDocument, ...] = (
    KnowledgeDocument(
        doc_id="recipe_blueberry_sunbutter_oats",
        doc_type=KnowledgeDocType.RECIPE,
        title="Warm Wild Blueberry & Sunflower Seed Butter Oats",
        content=(
            "Simmer rolled oats in unsweetened oat milk for 8 minutes, fold in frozen wild "
            "blueberries, and swirl in creamy sunflower seed butter. Nut-free, low-OAS "
            "breakfast ready in 12 minutes."
        ),
        tags=["breakfast", "low-oas", "high-fiber", "nut-free", "under-15-min", "vegan"],
        ingredients=[
            "whole grain rolled oats",
            "unsweetened oat milk",
            "wild blueberries",
            "roasted sunflower seeds",
        ],
        pollen_triggers=[],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 12,
            "catalog_skus": ["SB-GRN-001", "SB-DRY-002", "SB-PRD-002", "SB-PNT-002"],
        },
    ),
    KnowledgeDocument(
        doc_id="recipe_lemon_herb_chicken_quinoa",
        doc_type=KnowledgeDocType.RECIPE,
        title="Mediterranean Lemon Garlic Chicken & Quinoa Bowl",
        content=(
            "Sear boneless skinless chicken breast with extra virgin olive oil, garlic, yellow "
            "onion, and fresh lemon juice. Serve over tri-color quinoa with wilted baby spinach "
            "and roasted broccoli crowns. High-protein, birch and ragweed OAS friendly "
            "in 30 minutes."
        ),
        tags=[
            "dinner",
            "lunch",
            "high-protein",
            "mediterranean",
            "low-oas",
            "weeknight-under-35-min",
        ],
        ingredients=[
            "chicken breast",
            "tri-color quinoa",
            "baby spinach",
            "broccoli",
            "yellow onion",
            "garlic",
            "lemon",
            "extra virgin olive oil",
        ],
        pollen_triggers=[],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 30,
            "catalog_skus": [
                "SB-PRT-002",
                "SB-GRN-002",
                "SB-PRD-005",
                "SB-PRD-006",
                "SB-PRD-009",
                "SB-PRD-010",
            ],
        },
    ),
    KnowledgeDocument(
        doc_id="recipe_tofu_sweet_potato_sheetpan",
        doc_type=KnowledgeDocType.RECIPE,
        title="Roasted Extra-Firm Tofu, Sweet Potato & Red Bell Pepper Sheet Pan",
        content=(
            "Toss cubed extra-firm tofu, garnet sweet potatoes, red bell pepper strips, and "
            "broccoli florets with olive oil and garlic. Roast at 425F for 25 minutes and "
            "serve over jasmine brown rice. Celery-free, low-OAS high-protein plant dinner."
        ),
        tags=["dinner", "vegan", "high-protein", "low-oas", "sheet-pan", "weeknight-under-35-min"],
        ingredients=[
            "organic soybeans",
            "sweet potato",
            "red bell pepper",
            "broccoli",
            "garlic",
            "jasmine brown rice",
            "extra virgin olive oil",
        ],
        pollen_triggers=[],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 30,
            "catalog_skus": ["SB-PRT-003", "SB-PRD-007", "SB-PRD-008", "SB-PRD-006", "SB-GRN-003"],
        },
    ),
    KnowledgeDocument(
        doc_id="recipe_celery_free_chickpea_spinach_soup",
        doc_type=KnowledgeDocType.RECIPE,
        title="Celery-Free Herb Chickpea & Baby Spinach Soup",
        content=(
            "Saute yellow onion and garlic in olive oil, add cooked chickpeas and celery-free "
            "herb & garlic onion broth (SB-PNT-005), simmer 15 minutes, and stir in baby spinach "
            "and lemon zest. Avoids mirepoix celery hidden in standard vegetable broths."
        ),
        tags=[
            "soup",
            "lunch",
            "dinner",
            "celery-free",
            "low-oas",
            "high-protein",
            "budget-friendly",
        ],
        ingredients=[
            "cooked chickpeas",
            "yellow onion",
            "garlic",
            "baby spinach",
            "lemon",
            "thyme",
            "extra virgin olive oil",
        ],
        pollen_triggers=[],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 25,
            "catalog_skus": ["SB-PRT-005", "SB-PNT-005", "SB-PRD-005", "SB-PRD-009"],
        },
    ),
    KnowledgeDocument(
        doc_id="recipe_mediterranean_egg_pepper_skillet",
        doc_type=KnowledgeDocType.RECIPE,
        title="15-Minute Spinach, Red Bell Pepper & Egg Skillet",
        content=(
            "Saute sliced red bell peppers, yellow onion, and baby spinach in olive oil, then "
            "fold in pasture-raised eggs and serve alongside plain 2% Greek yogurt and fresh "
            "strawberries. Fast, high-protein, low-OAS meal."
        ),
        tags=["breakfast", "lunch", "high-protein", "low-oas", "vegetarian", "under-20-min"],
        ingredients=[
            "eggs",
            "red bell pepper",
            "baby spinach",
            "yellow onion",
            "cultured pasteurized milk",
            "strawberries",
            "extra virgin olive oil",
        ],
        pollen_triggers=[],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 15,
            "catalog_skus": ["SB-PRT-004", "SB-PRD-008", "SB-PRD-005", "SB-DRY-001", "SB-PRD-003"],
        },
    ),
    KnowledgeDocument(
        doc_id="recipe_baked_applesauce_oat_cups",
        doc_type=KnowledgeDocType.RECIPE,
        title="Baked Cinnamon Pasteurized Applesauce Oat Cups (Conditional Birch OAS)",
        content=(
            "Combine rolled oats, unsweetened pasteurized applesauce (SB-PRD-012), eggs, and "
            "oat milk; bake 22 minutes. Contains thoroughly cooked/pasteurized apple which "
            "requires explicit user HITL confirmation for birch pollen OAS profiles."
        ),
        tags=["breakfast", "snack", "conditional-hitl", "cooked-oas", "birch-cross-reactive"],
        ingredients=[
            "whole grain rolled oats",
            "cooked apples",
            "eggs",
            "unsweetened oat milk",
        ],
        pollen_triggers=["birch"],
        preparation_state=PreparationState.COOKED,
        metadata={
            "prep_minutes": 28,
            "requires_hitl_confirmation": True,
            "catalog_skus": ["SB-GRN-001", "SB-PRD-012", "SB-PRT-004", "SB-DRY-002"],
        },
    ),
)


@runtime_checkable
class KnowledgeRetriever(Protocol):
    """Protocol for recipe & OAS cross-reactivity retrieval backends."""

    async def retrieve(
        self,
        query: str,
        *,
        doc_type: KnowledgeDocType | str | None = None,
        top_k: int = 5,
        excluded_allergens: Sequence[str] = (),
    ) -> RetrievalResult:
        """Return ranked recipes or OAS rules matching ``query``."""
        ...


class LocalPersistentRetriever:
    """Deterministic recipe & OAS cross-reactivity retriever backed by ``PersistentStateStore``."""

    def __init__(self, store: PersistentStateStore) -> None:
        self._store = store

    async def index_document(self, doc: KnowledgeDocument) -> None:
        """Persist a single ``KnowledgeDocument`` into the backing store."""
        await self._store.initialize()
        await self._store.save_knowledge_document(doc)

    async def seed_default_recipes(self) -> int:
        """Seed curated synthetic low-OAS recipes into persistent storage (idempotent)."""
        await self._store.initialize()
        for recipe in DEFAULT_LOW_OAS_RECIPES:
            await self._store.save_knowledge_document(recipe)
        return len(DEFAULT_LOW_OAS_RECIPES)

    async def seed_from_profile(self, profile: UserAllergyProfile) -> int:
        """Index OAS cross-reactivity rules and tolerated staples from a user profile."""
        await self._store.initialize()
        count = 0
        for rule in profile.oas_cross_reactivities:
            doc = KnowledgeDocument(
                doc_id=f"oas_{profile.profile_id}_{rule.food_id}",
                doc_type=KnowledgeDocType.OAS_RULE,
                title=(
                    f"OAS Cross-Reactivity: {rule.food_id.title()} "
                    f"({rule.pollen_trigger} pollen)"
                ),
                content=(
                    f"Food: {rule.food_id} (aliases: {', '.join(rule.aliases)}). "
                    f"Linked pollen trigger: {rule.pollen_trigger}. "
                    f"Raw policy: {rule.raw_policy.value}. "
                    f"Cooked policy: {rule.cooked_policy.value}. "
                    f"Guidance: {rule.notes}"
                ),
                tags=[
                    "oas",
                    "cross-reactivity",
                    rule.pollen_trigger,
                    f"raw:{rule.raw_policy.value}",
                    f"cooked:{rule.cooked_policy.value}",
                ],
                ingredients=list(rule.aliases),
                pollen_triggers=[rule.pollen_trigger],
                metadata={
                    "food_id": rule.food_id,
                    "raw_policy": rule.raw_policy.value,
                    "cooked_policy": rule.cooked_policy.value,
                },
            )
            await self._store.save_knowledge_document(doc)
            count += 1

        if profile.tolerated_staples:
            staples_doc = KnowledgeDocument(
                doc_id=f"oas_{profile.profile_id}_tolerated_staples",
                doc_type=KnowledgeDocType.OAS_RULE,
                title="Profile Tolerated Low-OAS Staples",
                content="Tolerated staples: " + ", ".join(profile.tolerated_staples),
                tags=["oas", "tolerated", "low-oas", "staples"],
                ingredients=list(profile.tolerated_staples),
                pollen_triggers=[],
            )
            await self._store.save_knowledge_document(staples_doc)
            count += 1

        return count

    async def retrieve(
        self,
        query: str,
        *,
        doc_type: KnowledgeDocType | str | None = None,
        top_k: int = 5,
        excluded_allergens: Sequence[str] = (),
    ) -> RetrievalResult:
        """Search indexed recipes & OAS rules with deterministic TF/overlap scoring."""
        await self._store.initialize()
        docs = await self._store.list_knowledge_documents(doc_type=doc_type)

        safe_docs: list[KnowledgeDocument] = []
        excluded_count = 0
        for doc in docs:
            if _matches_excluded_allergen(doc, excluded_allergens):
                excluded_count += 1
                continue
            safe_docs.append(doc)

        query_tokens = _tokenize(query)
        safe_top_k = max(1, min(top_k, 25))
        if not safe_docs:
            return RetrievalResult(
                query=query,
                backend="local_persistent",
                matches=[],
                total_candidates=0,
                excluded_allergen_matches=excluded_count,
            )

        # Compute document frequency for lightweight IDF weighting across the local corpus.
        doc_freq: dict[str, int] = {}
        doc_token_maps: list[tuple[KnowledgeDocument, set[str], set[str], set[str]]] = []
        for doc in safe_docs:
            title_tokens = set(_tokenize(doc.title))
            tag_tokens = set(
                _tokenize(" ".join([*doc.tags, *doc.pollen_triggers, *doc.ingredients]))
            )
            body_tokens = set(_tokenize(doc.content))
            all_tokens = title_tokens | tag_tokens | body_tokens
            for tok in all_tokens:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1
            doc_token_maps.append((doc, title_tokens, tag_tokens, body_tokens))

        num_docs = len(safe_docs)
        scored: list[tuple[float, KnowledgeDocument]] = []
        for doc, title_tokens, tag_tokens, body_tokens in doc_token_maps:
            if not query_tokens:
                scored.append((1.0, doc))
                continue
            score = 0.0
            for qtok in query_tokens:
                idf = math.log((num_docs + 1.0) / (doc_freq.get(qtok, 0) + 1.0)) + 1.0
                if qtok in title_tokens:
                    score += 3.0 * idf
                if qtok in tag_tokens:
                    score += 2.0 * idf
                if qtok in body_tokens:
                    score += 1.0 * idf
            if score > 0.0:
                scored.append((round(score, 4), doc))

        scored.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
        matches = [
            RetrievalMatch(
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                title=doc.title,
                snippet=doc.content[:320],
                score=score,
                tags=doc.tags,
                ingredients=doc.ingredients,
                pollen_triggers=doc.pollen_triggers,
                preparation_state=doc.preparation_state,
            )
            for score, doc in scored[:safe_top_k]
        ]

        return RetrievalResult(
            query=query,
            backend="local_persistent",
            matches=matches,
            total_candidates=len(safe_docs),
            excluded_allergen_matches=excluded_count,
        )


class VertexAISearchRetriever:
    """Optional Vertex AI Search (Discovery Engine) adapter implementing ``KnowledgeRetriever``.

    Lazily imports ``google.cloud.discoveryengine_v1`` only when configured and
    invoked, sanitizes every returned snippet against prompt injection, filters
    out ``excluded_allergens``, and gracefully degrades to ``fallback`` when
    unavailable or unconfigured.
    """

    def __init__(
        self,
        *,
        serving_config: str | None = None,
        client: Any | None = None,
        fallback: KnowledgeRetriever | None = None,
    ) -> None:
        self._serving_config = serving_config
        self._client = client
        self._fallback = fallback
        self._logger = get_logger("safebite.memory.retriever")

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import discoveryengine_v1  # type: ignore[import-untyped]

            self._client = discoveryengine_v1.SearchServiceClient()
        return self._client

    def _search_sync(self, query: str, page_size: int) -> list[dict[str, Any]]:
        client = self._get_client()
        response = client.search(
            request={
                "serving_config": self._serving_config,
                "query": query,
                "page_size": page_size,
            }
        )
        items: list[dict[str, Any]] = []
        for entry in response:
            doc = getattr(entry, "document", None)
            if doc is None:
                continue
            struct_data = dict(getattr(doc, "struct_data", {}) or {})
            derived = dict(getattr(doc, "derived_struct_data", {}) or {})
            snippets = derived.get("snippets") or []
            snippet_text = ""
            if isinstance(snippets, list) and snippets:
                first = snippets[0]
                snippet_text = (
                    str(first.get("snippet", "")) if isinstance(first, dict) else str(first)
                )
            items.append(
                {
                    "id": str(getattr(doc, "id", "") or struct_data.get("doc_id", "vertex-doc")),
                    "title": str(struct_data.get("title") or derived.get("title") or "Untitled"),
                    "content": str(struct_data.get("content") or snippet_text or ""),
                    "doc_type": str(struct_data.get("doc_type") or KnowledgeDocType.RECIPE.value),
                    "tags": list(struct_data.get("tags") or []),
                    "ingredients": list(struct_data.get("ingredients") or []),
                    "pollen_triggers": list(struct_data.get("pollen_triggers") or []),
                }
            )
        return items

    async def retrieve(
        self,
        query: str,
        *,
        doc_type: KnowledgeDocType | str | None = None,
        top_k: int = 5,
        excluded_allergens: Sequence[str] = (),
    ) -> RetrievalResult:
        if not self._serving_config:
            if self._fallback is not None:
                return await self._fallback.retrieve(
                    query,
                    doc_type=doc_type,
                    top_k=top_k,
                    excluded_allergens=excluded_allergens,
                )
            return RetrievalResult(query=query, backend="vertex_ai_search_unconfigured", matches=[])

        safe_top_k = max(1, min(top_k, 25))
        try:
            raw_docs = await asyncio.to_thread(self._search_sync, query, safe_top_k * 2)
        except Exception as exc:
            self._logger.warning(
                "Vertex AI Search unavailable; falling back to local retriever",
                extra={
                    "event": "vertex_search_fallback",
                    "event_data": {"error_type": type(exc).__name__},
                },
            )
            if self._fallback is not None:
                return await self._fallback.retrieve(
                    query,
                    doc_type=doc_type,
                    top_k=top_k,
                    excluded_allergens=excluded_allergens,
                )
            return RetrievalResult(query=query, backend="vertex_ai_search_error", matches=[])

        wanted_type = doc_type.value if isinstance(doc_type, KnowledgeDocType) else doc_type
        matches: list[RetrievalMatch] = []
        excluded_count = 0

        for idx, raw in enumerate(raw_docs):
            sanitized_title = sanitize_external_text(raw.get("title"), max_length=200).text
            sanitized_content = sanitize_external_text(raw.get("content"), max_length=1000).text
            raw_type = str(raw.get("doc_type", KnowledgeDocType.RECIPE.value))
            try:
                resolved_type = KnowledgeDocType(raw_type)
            except ValueError:
                resolved_type = KnowledgeDocType.RECIPE

            if wanted_type and resolved_type.value != wanted_type:
                continue

            candidate = KnowledgeDocument(
                doc_id=str(raw.get("id", f"vertex_{idx}")),
                doc_type=resolved_type,
                title=sanitized_title or "Untitled",
                content=sanitized_content or sanitized_title or "No content",
                tags=[sanitize_external_text(t, max_length=60).text for t in raw.get("tags", [])],
                ingredients=[
                    sanitize_external_text(i, max_length=100).text
                    for i in raw.get("ingredients", [])
                ],
                pollen_triggers=[
                    sanitize_external_text(p, max_length=40).text
                    for p in raw.get("pollen_triggers", [])
                ],
            )
            if _matches_excluded_allergen(candidate, excluded_allergens):
                excluded_count += 1
                continue

            matches.append(
                RetrievalMatch(
                    doc_id=candidate.doc_id,
                    doc_type=candidate.doc_type,
                    title=candidate.title,
                    snippet=candidate.content[:320],
                    score=round(1.0 / (idx + 1), 4),
                    tags=candidate.tags,
                    ingredients=candidate.ingredients,
                    pollen_triggers=candidate.pollen_triggers,
                )
            )
            if len(matches) >= safe_top_k:
                break

        return RetrievalResult(
            query=query,
            backend="vertex_ai_search",
            matches=matches,
            total_candidates=len(raw_docs),
            excluded_allergen_matches=excluded_count,
        )
