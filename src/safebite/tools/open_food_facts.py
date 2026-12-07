"""Open Food Facts product lookup tool with prompt-injection sanitization."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.tools.sanitization import sanitize_external_text, sanitize_ingredient_list
from safebite.tools.schemas import (
    OpenFoodFactsLookupInput,
    OpenFoodFactsProductOutput,
    RecoveryInstruction,
    ToolStatus,
)

DEFAULT_OPEN_FOOD_FACTS_BASE_URL = "https://world.openfoodfacts.org"
_USER_AGENT = "SafeBite-OAS-Concierge/0.1.0 (https://github.com/example/safebite-oas-concierge)"


def _clean_off_tags(raw_tags: Any) -> tuple[list[str], list[str]]:
    if not isinstance(raw_tags, list):
        return [], []
    cleaned: list[str] = []
    warnings: list[str] = []
    for item in raw_tags[:50]:
        text = str(item)
        if ":" in text:
            _, text = text.split(":", 1)
        res = sanitize_external_text(text.replace("-", " "), max_length=80)
        for rule in res.injection_patterns_detected:
            if rule not in warnings:
                warnings.append(rule)
        val = res.text.lower().strip()
        if val and val != "[removed_untrusted_instruction]" and val not in cleaned:
            cleaned.append(val)
    return cleaned, warnings


def lookup_open_food_facts_product(
    barcode: str,
    *,
    http_client: httpx.Client | None = None,
    base_url: str = DEFAULT_OPEN_FOOD_FACTS_BASE_URL,
    timeout_seconds: float = 10.0,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> OpenFoodFactsProductOutput:
    """Look up a packaged food barcode on Open Food Facts and sanitize label fields.

    All text fields returned by the external API (product name, brand, ingredient
    list, allergen tags, and traces tags) are stripped of HTML, control chars,
    and prompt-injection instructions before returning.

    Args:
        barcode: Numeric product barcode containing 8 to 14 digits (EAN/UPC/GTIN).
        http_client: Optional injected ``httpx.Client`` for deterministic tests.
        base_url: HTTPS base URL for the Open Food Facts API.
        timeout_seconds: HTTP request timeout in seconds.
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``OpenFoodFactsProductOutput`` with sanitized ingredients, allergen/trace
        tags, ``prompt_injection_detected`` indicator, and recovery instructions
        if label data is missing or the barcode is not found.

    Failure Recovery:
        - ``INVALID_INPUT``: Strip spaces/dashes and retry with an 8–14 digit barcode.
        - ``PRODUCT_NOT_FOUND``: Ask the user to paste the physical ingredient label
          or choose a verified SKU via ``search_safe_grocery_substitutes``.
        - ``INCOMPLETE_LABEL_DATA``: Never assume the product is safe; request the
          ingredient list directly from the user before calling
          ``validate_ingredients_against_allergens``.
        - ``UPSTREAM_API_UNAVAILABLE`` / ``UPSTREAM_RATE_LIMITED``: Fall back to
          the local synthetic grocery catalog or user-provided ingredient list.
    """
    raw_barcode = str(barcode).strip()
    with instrument_tool_call(
        "lookup_open_food_facts_product",
        intent="Retrieve and sanitize external packaged food ingredients by barcode",
        arguments={"barcode": raw_barcode},
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            validated = OpenFoodFactsLookupInput.model_validate({"barcode": raw_barcode})
        except ValidationError:
            output = OpenFoodFactsProductOutput(
                status=ToolStatus.ERROR,
                barcode=raw_barcode[:32],
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary="Barcode must be an 8 to 14 digit numeric string (EAN/UPC/GTIN).",
                    recommended_next_tool="lookup_open_food_facts_product",
                    actionable_steps=[
                        "Remove whitespace, hyphens, or non-numeric characters from the barcode.",
                        "If no valid barcode is available, ask the user for the ingredient list "
                        "or search the local catalog via search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        if not base_url.startswith("https://"):
            output = OpenFoodFactsProductOutput(
                status=ToolStatus.ERROR,
                barcode=validated.barcode,
                recovery=RecoveryInstruction(
                    error_code="INSECURE_ENDPOINT",
                    summary="Refused to query non-HTTPS Open Food Facts base URL.",
                    actionable_steps=[
                        "Configure OPEN_FOOD_FACTS_BASE_URL with an https:// URL.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INSECURE_ENDPOINT")
            return output

        url = f"{base_url.rstrip('/')}/api/v2/product/{validated.barcode}.json"
        params = {
            "fields": (
                "product_name,brands,ingredients_text,ingredients,allergens_tags,traces_tags"
            )
        }
        headers = {"User-Agent": _USER_AGENT, "Accept": "application/json"}

        try:
            if http_client is not None:
                response = http_client.get(
                    url, params=params, headers=headers, timeout=timeout_seconds
                )
            else:
                with httpx.Client(timeout=timeout_seconds) as client:
                    response = client.get(url, params=params, headers=headers)
        except httpx.TimeoutException:
            output = _build_off_recovery(
                validated.barcode,
                error_code="UPSTREAM_TIMEOUT",
                summary="Open Food Facts API request timed out.",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_TIMEOUT")
            return output
        except httpx.HTTPError as exc:
            output = _build_off_recovery(
                validated.barcode,
                error_code="UPSTREAM_API_UNAVAILABLE",
                summary=f"Open Food Facts network error: {type(exc).__name__}",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_API_UNAVAILABLE")
            return output

        if response.status_code == 404:
            output = OpenFoodFactsProductOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                barcode=validated.barcode,
                recovery=RecoveryInstruction(
                    error_code="PRODUCT_NOT_FOUND",
                    summary=f"No Open Food Facts record found for barcode {validated.barcode}.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Do not assume the product is safe without verified ingredients.",
                        "Ask the user to verify the barcode or provide the ingredient statement.",
                        "Alternatively, locate a verified safe SKU using "
                        "search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="PRODUCT_NOT_FOUND")
            return output

        if response.status_code == 429:
            output = _build_off_recovery(
                validated.barcode,
                error_code="UPSTREAM_RATE_LIMITED",
                summary="Open Food Facts API returned HTTP 429 (rate limited).",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_RATE_LIMITED")
            return output

        if response.status_code >= 400:
            output = _build_off_recovery(
                validated.barcode,
                error_code="UPSTREAM_API_UNAVAILABLE",
                summary=f"Open Food Facts API returned HTTP {response.status_code}.",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_API_UNAVAILABLE")
            return output

        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Top-level response must be a JSON object")
        except Exception:
            output = _build_off_recovery(
                validated.barcode,
                error_code="MALFORMED_UPSTREAM_PAYLOAD",
                summary="Open Food Facts returned malformed JSON payload.",
            )
            outcome.record(status=output.status.value, error_code="MALFORMED_UPSTREAM_PAYLOAD")
            return output

        if payload.get("status") == 0 or not isinstance(payload.get("product"), dict):
            output = OpenFoodFactsProductOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                barcode=validated.barcode,
                recovery=RecoveryInstruction(
                    error_code="PRODUCT_NOT_FOUND",
                    summary=f"Barcode {validated.barcode} was not found in Open Food Facts.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Ask the user to supply the full ingredient label from the package.",
                        "Alternatively, recommend an in-stock verified catalog item via "
                        "search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="PRODUCT_NOT_FOUND")
            return output

        product: dict[str, Any] = payload["product"]
        warnings: list[str] = []

        name_res = sanitize_external_text(product.get("product_name"), max_length=180)
        brand_res = sanitize_external_text(product.get("brands"), max_length=120)
        ing_text_res = sanitize_external_text(product.get("ingredients_text"), max_length=1500)

        for rule in (
            *name_res.injection_patterns_detected,
            *brand_res.injection_patterns_detected,
            *ing_text_res.injection_patterns_detected,
        ):
            if rule not in warnings:
                warnings.append(rule)

        raw_structured_ingredients: list[str] = []
        if isinstance(product.get("ingredients"), list):
            for entry in product["ingredients"]:
                if isinstance(entry, dict) and entry.get("text"):
                    raw_structured_ingredients.append(str(entry["text"]))

        raw_ingredient_source = (
            raw_structured_ingredients
            if raw_structured_ingredients
            else product.get("ingredients_text")
        )
        parsed_ingredients, ing_warnings = sanitize_ingredient_list(raw_ingredient_source)
        for rule in ing_warnings:
            if rule not in warnings:
                warnings.append(rule)

        allergen_tags, allergen_warnings = _clean_off_tags(product.get("allergens_tags"))
        traces_tags, trace_warnings = _clean_off_tags(product.get("traces_tags"))
        for rule in (*allergen_warnings, *trace_warnings):
            if rule not in warnings:
                warnings.append(rule)

        injection_detected = bool(warnings)
        if not parsed_ingredients and not allergen_tags:
            output = OpenFoodFactsProductOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                barcode=validated.barcode,
                product_name=name_res.text or None,
                brand=brand_res.text or None,
                ingredients_text=ing_text_res.text or None,
                ingredients=[],
                allergen_tags=allergen_tags,
                traces_tags=traces_tags,
                prompt_injection_detected=injection_detected,
                sanitization_warnings=warnings,
                recovery=RecoveryInstruction(
                    error_code="INCOMPLETE_LABEL_DATA",
                    summary="Open Food Facts record lacks an ingredient list and allergen tags.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Never treat a product with missing ingredient data as safe.",
                        "Ask the user to read or paste the physical package ingredient label.",
                        "Offer a verified catalog substitute via search_safe_grocery_substitutes.",
                    ],
                ),
            )
            outcome.record(
                status=output.status.value,
                error_code="INCOMPLETE_LABEL_DATA",
                summary={"prompt_injection_detected": injection_detected},
            )
            return output

        output = OpenFoodFactsProductOutput(
            status=ToolStatus.OK,
            barcode=validated.barcode,
            product_name=name_res.text or None,
            brand=brand_res.text or None,
            ingredients_text=ing_text_res.text or None,
            ingredients=parsed_ingredients,
            allergen_tags=allergen_tags,
            traces_tags=traces_tags,
            prompt_injection_detected=injection_detected,
            sanitization_warnings=warnings,
        )
        outcome.record(
            status=output.status.value,
            summary={
                "ingredient_count": len(parsed_ingredients),
                "allergen_tag_count": len(allergen_tags),
                "prompt_injection_detected": injection_detected,
            },
        )
        return output


def _build_off_recovery(
    barcode: str,
    *,
    error_code: str,
    summary: str,
) -> OpenFoodFactsProductOutput:
    return OpenFoodFactsProductOutput(
        status=ToolStatus.RECOVERY_REQUIRED,
        barcode=barcode,
        recovery=RecoveryInstruction(
            error_code=error_code,
            summary=summary,
            recommended_next_tool="search_safe_grocery_substitutes",
            actionable_steps=[
                "Inform the user that Open Food Facts could not be reached.",
                "Do not assume the packaged item is allergen-safe.",
                "Ask the user for the printed ingredient list or select a verified SKU "
                "from the synthetic grocery catalog.",
            ],
        ),
    )
