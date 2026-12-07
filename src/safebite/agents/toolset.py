"""ADK-bound verb-noun tool functions wired to SafeBite's runtime context.

Each exported function exposes clean, JSON-schema-friendly parameters compatible
with ``google-adk==2.15.1`` ``FunctionTool``, while injecting the active
``UserAllergyProfile``, ``GroceryCatalog``, persistent store, retriever, and
background preference consolidator behind the scenes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from google.adk.tools import ToolContext
from opentelemetry import trace

from safebite.callbacks.hitl import (
    evaluate_cooked_substitution_hitl_gate,
)
from safebite.config import (
    SafeBiteSettings,
    load_allergy_profile,
    load_grocery_catalog,
    load_settings,
)
from safebite.memory.consolidation import AsyncPreferenceConsolidator
from safebite.memory.retriever import KnowledgeRetriever, LocalPersistentRetriever
from safebite.memory.store import PersistentStateStore, create_state_store
from safebite.observability.logging import get_logger
from safebite.observability.redaction import PIIRedactionMiddleware
from safebite.observability.tracing import get_tracer, instrument_tool_call
from safebite.schemas import GroceryCatalog, UserAllergyProfile
from safebite.tools.allergens import (
    validate_ingredients_against_allergens as _validate_ingredients_core,
)
from safebite.tools.catalog import (
    search_safe_grocery_substitutes as _search_substitutes_core,
)
from safebite.tools.checkout import (
    submit_mock_grocery_order as _submit_mock_order_core,
)
from safebite.tools.open_food_facts import (
    lookup_open_food_facts_product as _lookup_off_core,
)
from safebite.tools.pantry import (
    check_pantry_inventory as _check_pantry_core,
)
from safebite.tools.pollen import (
    check_regional_pollen_forecast as _check_pollen_core,
)
from safebite.tools.schemas import (
    NON_MEDICAL_DISCLAIMER,
    PantryInventoryOutput,
    PantryItem,
    RecoveryInstruction,
    ToolStatus,
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass
class SafeBiteRuntimeContext:
    """Dependency bundle shared across SafeBite agents, tools, and callbacks."""

    settings: SafeBiteSettings
    profile: UserAllergyProfile
    catalog: GroceryCatalog
    store: PersistentStateStore
    retriever: KnowledgeRetriever
    consolidator: AsyncPreferenceConsolidator
    redactor: PIIRedactionMiddleware
    base_dir: Path
    pantry_path: str = "data/pantry/sample_pantry.json"
    http_client: httpx.Client | None = None
    logger: logging.Logger | None = None
    tracer: trace.Tracer | None = None

    @classmethod
    def from_settings(
        cls,
        settings: SafeBiteSettings | None = None,
        *,
        profile: UserAllergyProfile | None = None,
        catalog: GroceryCatalog | None = None,
        store: PersistentStateStore | None = None,
        retriever: KnowledgeRetriever | None = None,
        redactor: PIIRedactionMiddleware | None = None,
        base_dir: Path | None = None,
        http_client: httpx.Client | None = None,
        logger: logging.Logger | None = None,
        tracer: trace.Tracer | None = None,
    ) -> SafeBiteRuntimeContext:
        """Construct a lazy, side-effect-free runtime context (no network/DB I/O at init)."""
        root = base_dir if base_dir is not None else _default_repo_root()
        active_settings = (
            settings
            if settings is not None
            else load_settings(env_file=root / ".env" if (root / ".env").is_file() else None)
        )
        active_redactor = (
            redactor
            if redactor is not None
            else PIIRedactionMiddleware(
                enable_cloud_dlp=active_settings.enable_cloud_dlp,
                project_id=active_settings.google_cloud_project,
                dlp_location=active_settings.dlp_location,
            )
        )
        active_profile = (
            profile
            if profile is not None
            else load_allergy_profile(active_settings, base_dir=root)
        )
        active_catalog = (
            catalog
            if catalog is not None
            else load_grocery_catalog(active_settings, base_dir=root)
        )
        active_store = (
            store
            if store is not None
            else create_state_store(active_settings, redactor=active_redactor)
        )
        active_retriever = (
            retriever
            if retriever is not None
            else LocalPersistentRetriever(active_store)
        )
        active_logger = logger if logger is not None else get_logger("safebite.tools")
        active_consolidator = AsyncPreferenceConsolidator(
            active_store,
            redactor=active_redactor,
            logger=active_logger,
        )
        return cls(
            settings=active_settings,
            profile=active_profile,
            catalog=active_catalog,
            store=active_store,
            retriever=active_retriever,
            consolidator=active_consolidator,
            redactor=active_redactor,
            base_dir=root,
            http_client=http_client,
            logger=active_logger,
            tracer=tracer,
        )


def build_agent_tools(runtime: SafeBiteRuntimeContext) -> dict[str, Any]:
    """Create ADK-compatible verb-noun tool callables bound to ``runtime``."""
    active_logger = runtime.logger if runtime.logger is not None else get_logger("safebite.tools")
    active_tracer = runtime.tracer if runtime.tracer is not None else get_tracer("safebite.tools")
    known_names = (runtime.profile.persona_name,) if runtime.profile.persona_name else ()

    def check_regional_pollen_forecast(
        latitude: float | None = None,
        longitude: float | None = None,
        pollen_types: list[str] | None = None,
        forecast_days: int = 3,
        timezone: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Query the public Open-Meteo API for regional pollen concentrations.

        Defaults to the active user profile's location and pollen sensitivities
        when optional coordinates or species are omitted. Updates session state
        with ``elevated_pollens`` so downstream OAS allergen checks can heighten
        cross-reactivity warnings.

        Args:
            latitude: Latitude in decimal degrees (-90 to 90). Defaults to profile location.
            longitude: Longitude in decimal degrees (-180 to 180). Defaults to profile location.
            pollen_types: Pollen species to check (e.g., ``["birch", "ragweed"]``).
            forecast_days: Forecast horizon in days (1 to 5).
            timezone: IANA timezone name (e.g., ``"America/Los_Angeles"``).

        Returns:
            JSON dict matching ``PollenForecastOutput`` with per-species risk levels,
            ``elevated_pollens``, and structured recovery guidance on upstream errors.
        """
        eff_lat = latitude if latitude is not None else runtime.profile.location.latitude
        eff_lon = longitude if longitude is not None else runtime.profile.location.longitude
        eff_tz = timezone or runtime.profile.location.timezone
        eff_pollens = (
            pollen_types
            if pollen_types is not None
            else [p.pollen_id for p in runtime.profile.pollen_sensitivities] or None
        )
        result = _check_pollen_core(
            latitude=eff_lat,
            longitude=eff_lon,
            pollen_types=eff_pollens,
            forecast_days=forecast_days,
            timezone=eff_tz,
            http_client=runtime.http_client,
            base_url=runtime.settings.open_meteo_pollen_url,
            timeout_seconds=runtime.settings.http_timeout_seconds,
            logger=active_logger,
            tracer=active_tracer,
        )
        payload = result.model_dump(mode="json")
        if tool_context is not None and result.status == ToolStatus.OK:
            tool_context.state["elevated_pollens"] = list(result.elevated_pollens)
            tool_context.state["pollen_overall_risk"] = result.overall_risk.value
        return payload

    async def check_pantry_inventory(
        category: str | None = None,
        include_expired: bool = False,
        reference_date: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Inspect persisted or local synthetic pantry inventory before planning meals.

        Prioritizes persisted pantry rows in SQLite/Firestore when populated for
        the active profile, falling back seamlessly to the local synthetic pantry
        fixture. Separates available, low-stock, and expired items.

        Args:
            category: Optional category filter (e.g., ``"grains"``, ``"produce"``).
            include_expired: If ``True``, return expired items in ``expired_items``.
            reference_date: Optional ISO ``YYYY-MM-DD`` reference date for expiry checks.

        Returns:
            JSON dict matching ``PantryInventoryOutput`` with restock SKU suggestions.
        """
        persisted_items = await runtime.store.load_pantry_items(runtime.profile.profile_id)
        if persisted_items:
            today = (
                datetime.fromisoformat(reference_date).date()
                if reference_date
                else datetime.now(tz=UTC).date()
            )
            filtered: list[PantryItem] = persisted_items
            if category:
                wanted = category.strip().lower()
                filtered = [i for i in persisted_items if i.category.lower() == wanted]
            available: list[PantryItem] = []
            low_stock: list[PantryItem] = []
            expired: list[PantryItem] = []
            restock_skus: list[str] = []
            for item in filtered:
                if item.expires_on < today:
                    if include_expired:
                        expired.append(item)
                    if item.catalog_sku and item.catalog_sku not in restock_skus:
                        restock_skus.append(item.catalog_sku)
                    continue
                if item.quantity <= 0:
                    if item.catalog_sku and item.catalog_sku not in restock_skus:
                        restock_skus.append(item.catalog_sku)
                    continue
                available.append(item)
                if item.quantity <= item.low_stock_threshold:
                    low_stock.append(item)
                    if item.catalog_sku and item.catalog_sku not in restock_skus:
                        restock_skus.append(item.catalog_sku)

            output = PantryInventoryOutput(
                status=ToolStatus.OK,
                pantry_id=f"persisted_{runtime.profile.profile_id}",
                reference_date=today,
                available_items=available,
                low_stock_items=low_stock,
                expired_items=expired,
                restock_suggested_skus=restock_skus,
            )
            payload = output.model_dump(mode="json")
        else:
            result = _check_pantry_core(
                pantry_path=runtime.pantry_path,
                category=category,
                include_expired=include_expired,
                reference_date=reference_date,
                base_dir=runtime.base_dir,
                logger=active_logger,
                tracer=active_tracer,
            )
            payload = result.model_dump(mode="json")

        if tool_context is not None:
            tool_context.state["pantry_restock_skus"] = payload.get("restock_suggested_skus", [])
        return payload

    def lookup_open_food_facts_product(
        barcode: str,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Look up a packaged grocery barcode on Open Food Facts with sanitization.

        Strips HTML, control characters, and prompt-injection patterns from
        external label fields before returning ingredients and allergen tags.

        Args:
            barcode: 8 to 14 digit numeric EAN/UPC/GTIN barcode.

        Returns:
            JSON dict matching ``OpenFoodFactsProductOutput`` with sanitized
            ingredients, allergen/trace tags, and injection detection flags.
        """
        result = _lookup_off_core(
            barcode=barcode,
            http_client=runtime.http_client,
            base_url=runtime.settings.open_food_facts_base_url,
            timeout_seconds=runtime.settings.http_timeout_seconds,
            logger=active_logger,
            tracer=active_tracer,
        )
        payload = result.model_dump(mode="json")
        if tool_context is not None and result.prompt_injection_detected:
            tool_context.state["last_off_injection_warnings"] = list(result.sanitization_warnings)
        return payload

    def validate_ingredients_against_allergens(
        item_name: str,
        ingredients: list[str],
        preparation_state: str = "raw",
        allergen_tags: list[str] | None = None,
        traces_tags: list[str] | None = None,
        sku: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Deterministically screen ingredients against primary allergens & OAS rules.

        Enforces zero-leak primary-allergen hard blocking and raw vs. cooked OAS
        cross-reactivity rules in pure Python using the active user profile and
        any currently elevated pollens in session state.

        Args:
            item_name: Product or dish display name.
            ingredients: List of ingredient strings to screen.
            preparation_state: One of ``raw``, ``cooked``, ``frozen``, ``dried``, ``processed``.
            allergen_tags: Optional explicit package allergen declarations.
            traces_tags: Optional cross-contact / "may contain" declarations.
            sku: Optional catalog SKU associated with the item.

        Returns:
            JSON dict matching ``IngredientValidationOutput`` with deterministic
            ``verdict``, conflict hits, HITL prompt if conditional, and recovery steps.
        """
        elevated = (
            list(tool_context.state.get("elevated_pollens") or [])
            if tool_context is not None
            else []
        )
        result = _validate_ingredients_core(
            item_name=item_name,
            ingredients=ingredients,
            profile=runtime.profile,
            preparation_state=preparation_state,
            allergen_tags=allergen_tags,
            traces_tags=traces_tags,
            elevated_pollens=elevated,
            sku=sku,
            logger=active_logger,
            tracer=active_tracer,
        )
        return result.model_dump(mode="json")

    def search_safe_grocery_substitutes(
        target_sku: str | None = None,
        query: str | None = None,
        category: str | None = None,
        max_price_usd: float | None = None,
        include_conditional_cooked: bool = False,
        limit: int = 5,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Search in-stock grocery catalog substitutes screened against all allergens.

        Deterministically filters out primary allergens, OAS ``avoid`` items,
        out-of-stock SKUs, and disliked ingredients. Excludes ``conditional_hitl``
        cooked OAS items unless ``include_conditional_cooked=True``.

        Args:
            target_sku: Optional out-of-stock or blocked SKU (`SB-XXX-000`) to replace.
            query: Optional keyword query across name, category, and ingredients.
            category: Optional category filter (e.g., ``"produce"``, ``"protein"``).
            max_price_usd: Optional unit price ceiling in USD.
            include_conditional_cooked: Include cooked OAS options needing HITL approval.
            limit: Maximum number of substitute candidates to return (1 to 20).

        Returns:
            JSON dict matching ``SubstituteSearchOutput`` with ranked safe SKUs.
        """
        elevated = (
            list(tool_context.state.get("elevated_pollens") or [])
            if tool_context is not None
            else []
        )
        result = _search_substitutes_core(
            profile=runtime.profile,
            catalog=runtime.catalog,
            target_sku=target_sku,
            query=query,
            category=category,
            max_price_usd=max_price_usd,
            include_conditional_cooked=include_conditional_cooked,
            elevated_pollens=elevated,
            limit=limit,
            logger=active_logger,
            tracer=active_tracer,
        )
        return result.model_dump(mode="json")

    async def retrieve_safe_recipes_and_oas_guidance(
        query: str,
        doc_type: str | None = None,
        top_k: int = 5,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Retrieve low-OAS recipes and OAS cross-reactivity guidance from local/Vertex memory.

        Automatically excludes any document referencing the active profile's
        primary allergens and seeds default synthetic recipes + profile OAS rules
        on first use if the local knowledge index is empty.

        Args:
            query: Natural-language search query (e.g., ``"high protein quinoa celery-free"``).
            doc_type: Optional filter: ``"recipe"``, ``"oas_rule"``, or ``"preference_note"``.
            top_k: Maximum number of ranked documents to return (1 to 10).

        Returns:
            JSON dict matching ``RetrievalResult`` with scored matches and snippets.
        """
        with instrument_tool_call(
            "retrieve_safe_recipes_and_oas_guidance",
            intent="Retrieve allergen-filtered low-OAS recipes and cross-reactivity rules",
            arguments={"query": query, "doc_type": doc_type, "top_k": top_k},
            logger=active_logger,
            tracer=active_tracer,
            redactor=runtime.redactor,
            known_names=known_names,
        ) as outcome:
            if isinstance(runtime.retriever, LocalPersistentRetriever):
                existing = await runtime.store.list_knowledge_documents()
                if not existing:
                    await runtime.retriever.seed_default_recipes()
                    await runtime.retriever.seed_from_profile(runtime.profile)

            excluded_terms: list[str] = []
            for allergen in runtime.profile.primary_allergens:
                excluded_terms.extend(
                    [allergen.allergen_id, allergen.display_name, *allergen.aliases]
                )

            result = await runtime.retriever.retrieve(
                query,
                doc_type=doc_type,
                top_k=max(1, min(top_k, 10)),
                excluded_allergens=excluded_terms,
            )
            outcome.record(
                status="ok",
                summary={
                    "backend": result.backend,
                    "match_count": len(result.matches),
                    "excluded_allergen_matches": result.excluded_allergen_matches,
                },
            )
            if tool_context is not None:
                tool_context.state["last_retrieval_backend"] = result.backend
            return result.model_dump(mode="json")

    def propose_cooked_produce_substitution(
        original_item: str,
        substitute_sku: str,
        reason: str = "Cooked/pasteurized OAS alternative requested",
        human_confirmed: bool = False,
        confirmation_token: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Propose or finalize a conditional cooked-produce OAS substitution with HITL gate.

        Hard-blocks primary allergens and OAS ``avoid`` items (such as cooked celery).
        Pauses with a substitution-bound confirmation token for ``conditional_hitl``
        cooked OAS items until ``human_confirmed=True`` and the exact matching token
        are provided by the user.

        Args:
            original_item: Raw or unavailable produce item being substituted.
            substitute_sku: Candidate catalog SKU (`SB-XXX-000`) to substitute.
            reason: Brief explanation of why this substitution is proposed.
            human_confirmed: ``True`` ONLY after the user explicitly approves the warning.
            confirmation_token: Exact ``CONFIRM-SUB-...`` token from the pause response.

        Returns:
            JSON dict indicating ``ok`` (approved), ``needs_confirmation`` (paused with
            token), or ``blocked`` (allergen/OAS conflict).
        """
        state: dict[str, Any] | Any = tool_context.state if tool_context is not None else {}
        args_payload: dict[str, Any] = {
            "original_item": original_item,
            "substitute_sku": substitute_sku,
            "reason": reason,
            "human_confirmed": human_confirmed,
            "confirmation_token": confirmation_token,
        }
        with instrument_tool_call(
            "propose_cooked_produce_substitution",
            intent="Validate and gate cooked OAS produce substitution via HITL confirmation",
            arguments={
                "original_item": original_item,
                "substitute_sku": substitute_sku,
                "human_confirmed": human_confirmed,
                "has_confirmation_token": bool(confirmation_token),
            },
            logger=active_logger,
            tracer=active_tracer,
            redactor=runtime.redactor,
            known_names=known_names,
        ) as outcome:
            gate_response = evaluate_cooked_substitution_hitl_gate(
                tool_args=args_payload,
                profile=runtime.profile,
                catalog=runtime.catalog,
                state=state,
            )
            if gate_response is not None:
                status = str(gate_response.get("status", ToolStatus.BLOCKED.value))
                rec = gate_response.get("recovery")
                err = (
                    str(rec.get("error_code"))
                    if isinstance(rec, dict) and rec.get("error_code")
                    else None
                )
                outcome.record(status=status, error_code=err)
                return gate_response

            by_sku = {item.sku: item for item in runtime.catalog.items}
            item = by_sku[substitute_sku.strip().upper()]
            payload = {
                "status": ToolStatus.OK.value,
                "substitution_approved": True,
                "original_item": original_item,
                "substitute_sku": item.sku,
                "substitute_name": item.name,
                "preparation_state": item.preparation_state.value,
                "reason": reason,
                "disclaimer": NON_MEDICAL_DISCLAIMER,
            }
            outcome.record(
                status=ToolStatus.OK.value,
                summary={"substitute_sku": item.sku, "substitution_approved": True},
            )
            return payload

    def submit_mock_grocery_order(
        items: list[dict[str, Any]],
        weekly_budget_cap_usd: float | None = None,
        human_confirmed: bool = False,
        confirmation_token: str | None = None,
        approved_conditional_skus: list[str] | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Validate a mock grocery cart and submit ONLY after explicit HITL confirmation.

        Enforces stock availability, 0% primary-allergen hard blocking, OAS avoid
        blocking, cooked-produce HITL approval, weekly budget cap, and an exact
        cart-bound confirmation token.

        Args:
            items: List of ``{"sku": "SB-XXX-000", "quantity": N}`` cart entries.
            weekly_budget_cap_usd: Optional stricter spending cap in USD.
            human_confirmed: ``True`` ONLY after explicit user approval of cart summary.
            confirmation_token: Exact ``CONFIRM-...`` token returned by preview call.
            approved_conditional_skus: Cooked OAS SKUs explicitly approved by the user.

        Returns:
            JSON dict matching ``MockOrderOutput`` (blocked, paused with token, or receipt).
        """
        state = tool_context.state if tool_context is not None else {}
        elevated = list(state.get("elevated_pollens") or [])
        merged_approved = sorted(
            set(approved_conditional_skus or [])
            | set(state.get("hitl_approved_conditional_skus") or [])
        )
        caps = [runtime.profile.weekly_budget_usd, runtime.settings.weekly_budget_cap_usd]
        if weekly_budget_cap_usd is not None and weekly_budget_cap_usd > 0:
            caps.append(float(weekly_budget_cap_usd))
        effective_cap = min(caps)

        result = _submit_mock_order_core(
            items=items,
            profile=runtime.profile,
            catalog=runtime.catalog,
            weekly_budget_cap_usd=effective_cap,
            human_confirmed=human_confirmed,
            confirmation_token=confirmation_token,
            approved_conditional_skus=merged_approved,
            elevated_pollens=elevated,
            logger=active_logger,
            tracer=active_tracer,
        )
        return result.model_dump(mode="json")

    async def record_user_meal_preference(
        note: str,
        category: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Schedule non-blocking background consolidation of a user meal preference.

        Scrubs all PII/PHI through ``PIIRedactionMiddleware`` BEFORE writing to
        persistent storage via ``asyncio.create_task`` so responses stay fast.

        Args:
            note: Natural-language meal, cooking-time, or ingredient preference note.
            category: Optional preference category hint (e.g., ``"liked_meal"``).

        Returns:
            JSON dict confirming asynchronous scheduling and redacted note preview.
        """
        session_id = "default_session"
        if tool_context is not None:
            inv = getattr(tool_context, "_invocation_context", None)
            if inv is not None and getattr(inv, "session", None) is not None:
                session_id = str(inv.session.id)

        cleaned_preview = runtime.redactor.redact_text(note, known_names=known_names)
        if not cleaned_preview.strip():
            return {
                "status": ToolStatus.ERROR.value,
                "scheduled": False,
                "recovery": RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary="Preference note must be a non-empty string.",
                    recommended_next_tool="record_user_meal_preference",
                    actionable_steps=["Provide a brief non-empty meal or grocery preference note."],
                ).model_dump(mode="json"),
            }

        extracted = {category: cleaned_preview} if category else None
        runtime.consolidator.schedule_consolidation(
            user_id=runtime.profile.profile_id,
            session_id=session_id,
            raw_notes=[note],
            extracted_preferences=extracted,
            known_names=known_names,
        )
        return {
            "status": ToolStatus.OK.value,
            "scheduled": True,
            "pending_background_tasks": runtime.consolidator.pending_count,
            "redacted_preview": cleaned_preview,
        }

    return {
        "check_regional_pollen_forecast": check_regional_pollen_forecast,
        "check_pantry_inventory": check_pantry_inventory,
        "lookup_open_food_facts_product": lookup_open_food_facts_product,
        "validate_ingredients_against_allergens": validate_ingredients_against_allergens,
        "search_safe_grocery_substitutes": search_safe_grocery_substitutes,
        "retrieve_safe_recipes_and_oas_guidance": retrieve_safe_recipes_and_oas_guidance,
        "propose_cooked_produce_substitution": propose_cooked_produce_substitution,
        "submit_mock_grocery_order": submit_mock_grocery_order,
        "record_user_meal_preference": record_user_meal_preference,
    }
