"""Open-Meteo public pollen forecast tool (`check_regional_pollen_forecast`)."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.tools.schemas import (
    PollenForecastInput,
    PollenForecastOutput,
    PollenMetric,
    PollenRiskLevel,
    RecoveryInstruction,
    ToolStatus,
)

DEFAULT_OPEN_METEO_POLLEN_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

_RISK_ORDER: dict[PollenRiskLevel, int] = {
    PollenRiskLevel.UNAVAILABLE: 0,
    PollenRiskLevel.NONE: 1,
    PollenRiskLevel.LOW: 2,
    PollenRiskLevel.MODERATE: 3,
    PollenRiskLevel.HIGH: 4,
    PollenRiskLevel.VERY_HIGH: 5,
}


def _classify_pollen_risk(peak_grains: float | None) -> PollenRiskLevel:
    if peak_grains is None:
        return PollenRiskLevel.UNAVAILABLE
    if peak_grains <= 0.0:
        return PollenRiskLevel.NONE
    if peak_grains <= 15.0:
        return PollenRiskLevel.LOW
    if peak_grains <= 80.0:
        return PollenRiskLevel.MODERATE
    if peak_grains <= 200.0:
        return PollenRiskLevel.HIGH
    return PollenRiskLevel.VERY_HIGH


def check_regional_pollen_forecast(
    latitude: float,
    longitude: float,
    pollen_types: list[str] | None = None,
    forecast_days: int = 3,
    timezone: str = "UTC",
    *,
    http_client: httpx.Client | None = None,
    base_url: str = DEFAULT_OPEN_METEO_POLLEN_URL,
    timeout_seconds: float = 10.0,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> PollenForecastOutput:
    """Query the public Open-Meteo Air Quality API for regional pollen levels.

    Retrieves hourly pollen concentration forecasts (grains/m^3), summarizes
    peak and mean values per species, and identifies currently elevated pollens
    (``moderate``, ``high``, or ``very_high``) so downstream OAS cross-reactivity
    checks can heighten seasonal warnings.

    Args:
        latitude: Geographic latitude in decimal degrees (``-90`` to ``90``).
        longitude: Geographic longitude in decimal degrees (``-180`` to ``180``).
        pollen_types: Optional subset of pollen species to query (``birch``,
            ``ragweed``, ``grass``, ``alder``, ``mugwort``, ``olive``). Defaults
            to all six supported species.
        forecast_days: Forecast horizon in days (``1`` to ``5``).
        timezone: IANA timezone identifier (e.g., ``"America/Los_Angeles"``).
        http_client: Optional injected ``httpx.Client`` for deterministic tests.
        base_url: HTTPS endpoint for the Open-Meteo Air Quality API.
        timeout_seconds: HTTP request timeout in seconds.
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``PollenForecastOutput`` with per-species ``PollenMetric`` readings,
        ``elevated_pollens``, ``overall_risk``, and non-medical disclaimer.

    Failure Recovery:
        - ``INVALID_INPUT``: Re-call with valid coordinates (lat ``-90..90``,
          lon ``-180..180``), ``forecast_days`` in ``1..5``, and supported pollen IDs.
        - ``UPSTREAM_RATE_LIMITED`` / ``UPSTREAM_API_UNAVAILABLE`` /
          ``MALFORMED_UPSTREAM_PAYLOAD``: Proceed conservatively using the user
          profile's ``peak_months`` seasonal metadata and treat cross-reactive
          pollens as potentially elevated during ingredient validation.
    """
    raw_args: dict[str, Any] = {
        "latitude": latitude,
        "longitude": longitude,
        "pollen_types": pollen_types,
        "forecast_days": forecast_days,
        "timezone": timezone,
    }
    with instrument_tool_call(
        "check_regional_pollen_forecast",
        intent="Fetch regional pollen concentration forecast for OAS cross-reactivity awareness",
        arguments=raw_args,
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            req_payload = {
                "latitude": latitude,
                "longitude": longitude,
                "forecast_days": forecast_days,
                "timezone": timezone,
            }
            if pollen_types is not None:
                req_payload["pollen_types"] = pollen_types
            validated = PollenForecastInput.model_validate(req_payload)
        except ValidationError as exc:
            first_error = exc.errors()[0]["msg"] if exc.errors() else "Invalid forecast parameters"
            output = PollenForecastOutput(
                status=ToolStatus.ERROR,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Invalid pollen forecast input: {first_error}",
                    recommended_next_tool="check_regional_pollen_forecast",
                    actionable_steps=[
                        "Verify latitude is within [-90, 90] and longitude is within [-180, 180].",
                        "Use forecast_days between 1 and 5.",
                        "Restrict pollen_types to: alder, birch, grass, mugwort, olive, ragweed.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        if not base_url.startswith("https://"):
            output = PollenForecastOutput(
                status=ToolStatus.ERROR,
                latitude=validated.latitude,
                longitude=validated.longitude,
                forecast_days=validated.forecast_days,
                timezone=validated.timezone,
                recovery=RecoveryInstruction(
                    error_code="INSECURE_ENDPOINT",
                    summary="Refused to call non-HTTPS pollen forecast endpoint.",
                    actionable_steps=[
                        "Configure OPEN_METEO_POLLEN_URL with an https:// endpoint.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INSECURE_ENDPOINT")
            return output

        hourly_fields = [f"{p}_pollen" for p in validated.pollen_types]
        params = {
            "latitude": validated.latitude,
            "longitude": validated.longitude,
            "hourly": ",".join(hourly_fields),
            "forecast_days": validated.forecast_days,
            "timezone": validated.timezone,
        }

        try:
            if http_client is not None:
                response = http_client.get(base_url, params=params, timeout=timeout_seconds)
            else:
                with httpx.Client(timeout=timeout_seconds) as client:
                    response = client.get(base_url, params=params)
        except httpx.TimeoutException:
            output = _build_upstream_recovery(
                validated,
                error_code="UPSTREAM_TIMEOUT",
                summary="Open-Meteo pollen API request timed out.",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_TIMEOUT")
            return output
        except httpx.HTTPError as exc:
            output = _build_upstream_recovery(
                validated,
                error_code="UPSTREAM_API_UNAVAILABLE",
                summary=f"Open-Meteo pollen API network error: {type(exc).__name__}",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_API_UNAVAILABLE")
            return output

        if response.status_code == 429:
            output = _build_upstream_recovery(
                validated,
                error_code="UPSTREAM_RATE_LIMITED",
                summary="Open-Meteo pollen API returned HTTP 429 (rate limited).",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_RATE_LIMITED")
            return output

        if response.status_code >= 400:
            output = _build_upstream_recovery(
                validated,
                error_code="UPSTREAM_API_UNAVAILABLE",
                summary=f"Open-Meteo pollen API returned HTTP {response.status_code}.",
            )
            outcome.record(status=output.status.value, error_code="UPSTREAM_API_UNAVAILABLE")
            return output

        try:
            payload = response.json()
            hourly = payload.get("hourly")
            hourly_units = payload.get("hourly_units") or {}
            if not isinstance(hourly, dict):
                raise ValueError("Missing 'hourly' object in Open-Meteo response")
        except Exception:
            output = _build_upstream_recovery(
                validated,
                error_code="MALFORMED_UPSTREAM_PAYLOAD",
                summary=(
                    "Open-Meteo response JSON did not match the expected hourly forecast shape."
                ),
            )
            outcome.record(status=output.status.value, error_code="MALFORMED_UPSTREAM_PAYLOAD")
            return output

        readings: list[PollenMetric] = []
        elevated_pollens: list[str] = []
        overall_risk = PollenRiskLevel.UNAVAILABLE

        for pollen_id in validated.pollen_types:
            field_name = f"{pollen_id}_pollen"
            raw_series = hourly.get(field_name)
            numeric_values: list[float] = []
            if isinstance(raw_series, list):
                for val in raw_series:
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                        numeric_values.append(float(val))

            peak = round(max(numeric_values), 2) if numeric_values else None
            mean = (
                round(sum(numeric_values) / len(numeric_values), 2) if numeric_values else None
            )
            risk = _classify_pollen_risk(peak)
            if risk in {PollenRiskLevel.MODERATE, PollenRiskLevel.HIGH, PollenRiskLevel.VERY_HIGH}:
                elevated_pollens.append(pollen_id)
            if _RISK_ORDER[risk] > _RISK_ORDER[overall_risk]:
                overall_risk = risk

            readings.append(
                PollenMetric(
                    pollen_id=pollen_id,
                    open_meteo_field=field_name,
                    unit=str(hourly_units.get(field_name, "grains/m³")),
                    peak_value=peak,
                    mean_value=mean,
                    sample_count=len(numeric_values),
                    risk_level=risk,
                )
            )

        output = PollenForecastOutput(
            status=ToolStatus.OK,
            latitude=validated.latitude,
            longitude=validated.longitude,
            forecast_days=validated.forecast_days,
            timezone=str(payload.get("timezone") or validated.timezone),
            readings=readings,
            elevated_pollens=elevated_pollens,
            overall_risk=overall_risk,
        )
        outcome.record(
            status=output.status.value,
            summary={
                "overall_risk": overall_risk.value,
                "elevated_pollens": elevated_pollens,
                "species_count": len(readings),
            },
        )
        return output


def _build_upstream_recovery(
    validated: PollenForecastInput,
    *,
    error_code: str,
    summary: str,
) -> PollenForecastOutput:
    return PollenForecastOutput(
        status=ToolStatus.RECOVERY_REQUIRED,
        latitude=validated.latitude,
        longitude=validated.longitude,
        forecast_days=validated.forecast_days,
        timezone=validated.timezone,
        overall_risk=PollenRiskLevel.UNAVAILABLE,
        recovery=RecoveryInstruction(
            error_code=error_code,
            summary=summary,
            recommended_next_tool="validate_ingredients_against_allergens",
            actionable_steps=[
                "Inform the user that live regional pollen data is temporarily unavailable.",
                "Fall back conservatively to the user profile's seasonal peak_months sensitivity.",
                "Pass user-sensitive pollen IDs in elevated_pollens when calling "
                "validate_ingredients_against_allergens so cooked OAS warnings remain active.",
            ],
        ),
    )
