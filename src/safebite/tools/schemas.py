"""Strict Pydantic v2 input/output schemas for all SafeBite verb-noun tools."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import Field, field_validator

from safebite.schemas import (
    OASPreparationPolicy,
    PreparationState,
    StrictBaseModel,
)

NON_MEDICAL_DISCLAIMER = (
    "SafeBite provides deterministic ingredient screening for informational planning only. "
    "It does not diagnose allergies, recommend medications, or guarantee food is medically safe. "
    "Always verify physical packaging labels and consult a board-certified allergist."
)


class ToolStatus(StrEnum):
    """Standardized execution status returned by all SafeBite tools."""

    OK = "ok"
    BLOCKED = "blocked"
    NEEDS_CONFIRMATION = "needs_confirmation"
    RECOVERY_REQUIRED = "recovery_required"
    ERROR = "error"


class PollenRiskLevel(StrEnum):
    """Qualitative environmental pollen burden classification (grains/m^3)."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"
    UNAVAILABLE = "unavailable"


class AllergenVerdict(StrEnum):
    """Deterministic safety classification for an item or recipe."""

    SAFE_NO_CONFLICTS_FOUND = "safe_no_conflicts_found"
    CONDITIONAL_HITL = "conditional_hitl"
    BLOCKED_OAS_AVOID = "blocked_oas_avoid"
    BLOCKED_PRIMARY_ALLERGEN = "blocked_primary_allergen"
    INSUFFICIENT_DATA = "insufficient_data"


class RecoveryInstruction(StrictBaseModel):
    """Structured, LLM-actionable recovery plan returned whenever a tool cannot complete."""

    error_code: str = Field(min_length=2, max_length=64, pattern=r"^[A-Z0-9_]+$")
    summary: str = Field(min_length=5, max_length=500)
    recommended_next_tool: str | None = None
    actionable_steps: list[str] = Field(min_length=1)
    suggested_substitute_skus: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. check_regional_pollen_forecast
# ---------------------------------------------------------------------------


class PollenForecastInput(StrictBaseModel):
    """Validated request parameters for ``check_regional_pollen_forecast``."""

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    pollen_types: list[str] = Field(
        default_factory=lambda: ["birch", "ragweed", "grass", "alder", "mugwort", "olive"],
        min_length=1,
        max_length=10,
    )
    forecast_days: int = Field(default=3, ge=1, le=5)
    timezone: str = Field(default="UTC", min_length=1, max_length=64)

    @field_validator("pollen_types")
    @classmethod
    def _normalize_pollen_types(cls, values: list[str]) -> list[str]:
        allowed = {"birch", "ragweed", "grass", "alder", "mugwort", "olive"}
        cleaned: list[str] = []
        for raw in values:
            key = raw.strip().lower().removesuffix("_pollen")
            if key not in allowed:
                raise ValueError(
                    f"Unsupported pollen type '{raw}'. Allowed values: {sorted(allowed)}"
                )
            if key not in cleaned:
                cleaned.append(key)
        return cleaned


class PollenMetric(StrictBaseModel):
    """Aggregated forecast reading for a single environmental pollen species."""

    pollen_id: str
    open_meteo_field: str
    unit: str = "grains/m³"
    peak_value: float | None = Field(default=None, ge=0.0)
    mean_value: float | None = Field(default=None, ge=0.0)
    sample_count: int = Field(default=0, ge=0)
    risk_level: PollenRiskLevel


class PollenForecastOutput(StrictBaseModel):
    """Structured output returned by ``check_regional_pollen_forecast``."""

    status: ToolStatus
    source: str = "open-meteo"
    latitude: float | None = None
    longitude: float | None = None
    forecast_days: int | None = None
    timezone: str = "UTC"
    readings: list[PollenMetric] = Field(default_factory=list)
    elevated_pollens: list[str] = Field(default_factory=list)
    overall_risk: PollenRiskLevel = PollenRiskLevel.UNAVAILABLE
    recovery: RecoveryInstruction | None = None
    disclaimer: str = NON_MEDICAL_DISCLAIMER


# ---------------------------------------------------------------------------
# 2. lookup_open_food_facts_product
# ---------------------------------------------------------------------------


class OpenFoodFactsLookupInput(StrictBaseModel):
    """Validated request parameters for ``lookup_open_food_facts_product``."""

    barcode: str = Field(pattern=r"^\d{8,14}$")


class OpenFoodFactsProductOutput(StrictBaseModel):
    """Sanitized product label output from ``lookup_open_food_facts_product``."""

    status: ToolStatus
    source: str = "open-food-facts"
    barcode: str
    product_name: str | None = None
    brand: str | None = None
    ingredients_text: str | None = None
    ingredients: list[str] = Field(default_factory=list)
    allergen_tags: list[str] = Field(default_factory=list)
    traces_tags: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    sanitization_warnings: list[str] = Field(default_factory=list)
    recovery: RecoveryInstruction | None = None
    disclaimer: str = NON_MEDICAL_DISCLAIMER


# ---------------------------------------------------------------------------
# 3. check_pantry_inventory
# ---------------------------------------------------------------------------


class PantryItem(StrictBaseModel):
    """Single item stored in the local synthetic pantry fixture."""

    item_id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=160)
    category: str = Field(min_length=1, max_length=64)
    quantity: float = Field(ge=0.0)
    unit: str = Field(min_length=1, max_length=32)
    low_stock_threshold: float = Field(default=0.0, ge=0.0)
    expires_on: date
    catalog_sku: str | None = Field(default=None, pattern=r"^SB-[A-Z]{3}-\d{3}$")
    preparation_state: PreparationState = PreparationState.PROCESSED
    ingredients: list[str] = Field(min_length=1)


class PantryInventoryFixture(StrictBaseModel):
    """Schema validating `data/pantry/sample_pantry.json`."""

    schema_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    pantry_id: str = Field(min_length=1, max_length=80)
    is_synthetic: bool = True
    updated_at: date
    items: list[PantryItem] = Field(default_factory=list)


class PantryInventoryInput(StrictBaseModel):
    """Validated request parameters for ``check_pantry_inventory``."""

    pantry_path: str = Field(default="data/pantry/sample_pantry.json", min_length=1)
    category: str | None = None
    include_expired: bool = False
    reference_date: date | None = None


class PantryInventoryOutput(StrictBaseModel):
    """Structured inventory snapshot returned by ``check_pantry_inventory``."""

    status: ToolStatus
    pantry_id: str | None = None
    reference_date: date
    available_items: list[PantryItem] = Field(default_factory=list)
    low_stock_items: list[PantryItem] = Field(default_factory=list)
    expired_items: list[PantryItem] = Field(default_factory=list)
    restock_suggested_skus: list[str] = Field(default_factory=list)
    recovery: RecoveryInstruction | None = None


# ---------------------------------------------------------------------------
# 4. validate_ingredients_against_allergens
# ---------------------------------------------------------------------------


class IngredientValidationInput(StrictBaseModel):
    """Validated request parameters for ``validate_ingredients_against_allergens``."""

    item_name: str = Field(min_length=1, max_length=200)
    ingredients: list[str] = Field(default_factory=list)
    preparation_state: PreparationState = PreparationState.RAW
    allergen_tags: list[str] = Field(default_factory=list)
    traces_tags: list[str] = Field(default_factory=list)
    elevated_pollens: list[str] = Field(default_factory=list)
    sku: str | None = None


class PrimaryAllergenHit(StrictBaseModel):
    """Details of a deterministic primary-allergen conflict."""

    allergen_id: str
    display_name: str
    matched_alias: str
    matched_in_field: str
    matched_text: str
    severity: str


class OASConflictHit(StrictBaseModel):
    """Details of a deterministic OAS cross-reactivity conflict."""

    food_id: str
    pollen_trigger: str
    matched_alias: str
    matched_in_field: str
    matched_text: str
    preparation_state: PreparationState
    applied_policy: OASPreparationPolicy
    pollen_currently_elevated: bool
    notes: str


class IngredientValidationOutput(StrictBaseModel):
    """Deterministic safety check output from ``validate_ingredients_against_allergens``."""

    status: ToolStatus
    verdict: AllergenVerdict
    item_name: str
    sku: str | None = None
    preparation_state: PreparationState
    is_safe: bool
    requires_hitl_confirmation: bool = False
    primary_allergen_hits: list[PrimaryAllergenHit] = Field(default_factory=list)
    oas_conflicts: list[OASConflictHit] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    hitl_prompt: str | None = None
    recovery: RecoveryInstruction | None = None
    disclaimer: str = NON_MEDICAL_DISCLAIMER


# ---------------------------------------------------------------------------
# 5. search_safe_grocery_substitutes
# ---------------------------------------------------------------------------


class SubstituteSearchInput(StrictBaseModel):
    """Validated request parameters for ``search_safe_grocery_substitutes``."""

    target_sku: str | None = Field(default=None, pattern=r"^SB-[A-Z]{3}-\d{3}$")
    query: str | None = Field(default=None, max_length=120)
    category: str | None = Field(default=None, max_length=64)
    max_price_usd: float | None = Field(default=None, gt=0.0, le=1000.0)
    include_conditional_cooked: bool = False
    elevated_pollens: list[str] = Field(default_factory=list)
    limit: int = Field(default=5, ge=1, le=20)


class SafeSubstituteCandidate(StrictBaseModel):
    """Single safe (or conditional-HITL) substitute option from the catalog."""

    sku: str
    name: str
    category: str
    unit: str
    price_usd: float
    stock_qty: int
    preparation_state: PreparationState
    verdict: AllergenVerdict
    requires_hitl_confirmation: bool = False
    is_curated_substitute: bool = False
    reason: str
    warnings: list[str] = Field(default_factory=list)


class SubstituteSearchOutput(StrictBaseModel):
    """Structured output returned by ``search_safe_grocery_substitutes``."""

    status: ToolStatus
    target_sku: str | None = None
    query: str | None = None
    substitutes: list[SafeSubstituteCandidate] = Field(default_factory=list)
    excluded_count: int = Field(default=0, ge=0)
    excluded_reasons: dict[str, int] = Field(default_factory=dict)
    recovery: RecoveryInstruction | None = None
    disclaimer: str = NON_MEDICAL_DISCLAIMER


# ---------------------------------------------------------------------------
# 6. submit_mock_grocery_order
# ---------------------------------------------------------------------------


class CartLineItemInput(StrictBaseModel):
    """Single line item requested in a mock grocery order."""

    sku: str = Field(pattern=r"^SB-[A-Z]{3}-\d{3}$")
    quantity: int = Field(ge=1, le=50)


class MockOrderInput(StrictBaseModel):
    """Validated request parameters for ``submit_mock_grocery_order``."""

    items: list[CartLineItemInput] = Field(min_length=1, max_length=50)
    weekly_budget_cap_usd: float | None = Field(default=None, gt=0.0, le=5000.0)
    human_confirmed: bool = False
    confirmation_token: str | None = Field(default=None, max_length=64)
    approved_conditional_skus: list[str] = Field(default_factory=list)
    elevated_pollens: list[str] = Field(default_factory=list)


class OrderLineSummary(StrictBaseModel):
    """Validated line item inside a mock checkout preview or receipt."""

    sku: str
    name: str
    quantity: int
    unit_price_usd: float
    line_total_usd: float
    preparation_state: PreparationState
    verdict: AllergenVerdict
    conditional_hitl_approved: bool = False


class MockOrderOutput(StrictBaseModel):
    """Structured receipt, pause, or block response from ``submit_mock_grocery_order``."""

    status: ToolStatus
    is_mock_order: bool = True
    order_submitted: bool = False
    order_id: str | None = None
    currency: str = "USD"
    line_items: list[OrderLineSummary] = Field(default_factory=list)
    total_usd: float = Field(default=0.0, ge=0.0)
    weekly_budget_cap_usd: float = Field(default=0.0, ge=0.0)
    remaining_budget_usd: float | None = None
    pending_confirmation_token: str | None = None
    unapproved_conditional_skus: list[str] = Field(default_factory=list)
    blocked_skus: list[str] = Field(default_factory=list)
    recovery: RecoveryInstruction | None = None
    disclaimer: str = NON_MEDICAL_DISCLAIMER
