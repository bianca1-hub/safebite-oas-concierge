"""Strict Pydantic v2 domain schemas for SafeBite OAS Concierge.

All external data, configuration profiles, and catalog fixtures are validated
through these schemas before entering agent prompts or deterministic safety logic.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictBaseModel(BaseModel):
    """Base schema rejecting unknown fields and trimming outer whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SeverityLevel(StrEnum):
    """Qualitative allergy or pollen sensitivity severity."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    SEVERE = "severe"


class ReactionType(StrEnum):
    """Allergic reaction category distinguishing systemic vs localized OAS."""

    SYSTEMIC = "systemic"
    LOCALIZED_OAS = "localized_oas"


class PrimaryAllergenAction(StrEnum):
    """Deterministic enforcement action for primary allergens."""

    HARD_BLOCK = "hard_block"


class OASPreparationPolicy(StrEnum):
    """Handling policy for an OAS cross-reactive food in a given preparation state."""

    ALLOW = "allow"
    AVOID = "avoid"
    CONDITIONAL_HITL = "conditional_hitl"


class PreparationState(StrEnum):
    """Processing or thermal preparation state of a catalog item."""

    RAW = "raw"
    COOKED = "cooked"
    FROZEN = "frozen"
    DRIED = "dried"
    PROCESSED = "processed"


class SecretResolutionSource(StrEnum):
    """Tracks where a secret or config payload was resolved (never its value)."""

    SECRET_MANAGER = "secret_manager"  # noqa: S105
    ENVIRONMENT = "environment"
    DOTENV = "dotenv"
    DEFAULT = "default"
    MISSING = "missing"


class LocationInfo(StrictBaseModel):
    """Geographic location used to query public regional pollen forecasts."""

    city: str = Field(min_length=1, max_length=120)
    region: str = Field(min_length=1, max_length=120)
    country_code: str = Field(min_length=2, max_length=2, pattern=r"^[A-Z]{2}$")
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    timezone: str = Field(min_length=1, max_length=64)


class PrimaryAllergen(StrictBaseModel):
    """Primary allergen that must always be deterministically hard-blocked."""

    allergen_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    display_name: str = Field(min_length=1, max_length=120)
    aliases: list[str] = Field(min_length=1)
    severity: SeverityLevel
    reaction_type: ReactionType
    heat_stable: bool = True
    policy_action: PrimaryAllergenAction = PrimaryAllergenAction.HARD_BLOCK
    notes: str = Field(default="", max_length=500)

    @field_validator("aliases")
    @classmethod
    def _normalize_aliases(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip().lower() for v in values if v.strip()]
        if not cleaned:
            raise ValueError("aliases must contain at least one non-empty string")
        return cleaned


class PollenSensitivity(StrictBaseModel):
    """Environmental pollen trigger mapped to an Open-Meteo pollen forecast field."""

    pollen_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    display_name: str = Field(min_length=1, max_length=120)
    open_meteo_field: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    severity: SeverityLevel
    peak_months: list[int] = Field(min_length=1)

    @field_validator("peak_months")
    @classmethod
    def _validate_months(cls, months: list[int]) -> list[int]:
        if any(m < 1 or m > 12 for m in months):
            raise ValueError("peak_months entries must be between 1 and 12")
        return sorted(set(months))


class OASCrossReactivity(StrictBaseModel):
    """Cross-reactive food policy linking a produce item to its triggering pollen."""

    food_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    aliases: list[str] = Field(min_length=1)
    pollen_trigger: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    raw_policy: OASPreparationPolicy
    cooked_policy: OASPreparationPolicy
    notes: str = Field(default="", max_length=500)

    @field_validator("aliases")
    @classmethod
    def _normalize_aliases(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip().lower() for v in values if v.strip()]
        if not cleaned:
            raise ValueError("aliases must contain at least one non-empty string")
        return cleaned


class UserAllergyProfile(StrictBaseModel):
    """Validated user profile defining primary allergens, OAS triggers, and preferences."""

    schema_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    profile_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-z0-9_-]+$")
    is_synthetic: bool = True
    persona_name: str = Field(min_length=1, max_length=120)
    location: LocationInfo
    household_size: int = Field(ge=1, le=20)
    weekly_budget_usd: float = Field(gt=0.0, le=5000.0)
    dietary_preferences: list[str] = Field(default_factory=list)
    disliked_ingredients: list[str] = Field(default_factory=list)
    primary_allergens: list[PrimaryAllergen] = Field(default_factory=list)
    pollen_sensitivities: list[PollenSensitivity] = Field(default_factory=list)
    oas_cross_reactivities: list[OASCrossReactivity] = Field(default_factory=list)
    tolerated_staples: list[str] = Field(default_factory=list)
    medical_disclaimer_acknowledged: bool
    disclaimer: str = Field(min_length=10, max_length=600)

    @model_validator(mode="after")
    def _validate_cross_references(self) -> UserAllergyProfile:
        pollen_ids = {p.pollen_id for p in self.pollen_sensitivities}
        for entry in self.oas_cross_reactivities:
            if entry.pollen_trigger not in pollen_ids:
                raise ValueError(
                    f"OAS food '{entry.food_id}' references unknown pollen_trigger "
                    f"'{entry.pollen_trigger}'"
                )
        return self


class CatalogItem(StrictBaseModel):
    """Single grocery SKU in the synthetic SafeBite catalog."""

    sku: str = Field(pattern=r"^SB-[A-Z]{3}-\d{3}$")
    name: str = Field(min_length=1, max_length=160)
    category: str = Field(min_length=1, max_length=64)
    unit: str = Field(min_length=1, max_length=40)
    price_usd: float = Field(gt=0.0, le=1000.0)
    in_stock: bool
    stock_qty: int = Field(ge=0)
    preparation_state: PreparationState
    ingredients: list[str] = Field(min_length=1)
    allergen_tags: list[str] = Field(default_factory=list)
    pollen_cross_reactivity: list[str] = Field(default_factory=list)
    substitute_skus: list[str] = Field(default_factory=list)
    dietary_tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_stock_consistency(self) -> CatalogItem:
        if self.in_stock and self.stock_qty == 0:
            raise ValueError(f"SKU '{self.sku}' is marked in_stock=True with stock_qty=0")
        if not self.in_stock and self.stock_qty > 0:
            raise ValueError(f"SKU '{self.sku}' is marked in_stock=False with stock_qty>0")
        return self


class GroceryCatalog(StrictBaseModel):
    """Validated grocery catalog fixture enforcing unique SKUs and valid substitutes."""

    schema_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    catalog_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-z0-9_-]+$")
    is_synthetic: bool = True
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    items: list[CatalogItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_catalog_integrity(self) -> GroceryCatalog:
        sku_map: dict[str, CatalogItem] = {}
        for item in self.items:
            if item.sku in sku_map:
                raise ValueError(f"Duplicate SKU detected in catalog: '{item.sku}'")
            sku_map[item.sku] = item

        for item in self.items:
            for sub_sku in item.substitute_skus:
                if sub_sku == item.sku:
                    raise ValueError(f"SKU '{item.sku}' cannot list itself as a substitute")
                if sub_sku not in sku_map:
                    raise ValueError(
                        f"SKU '{item.sku}' references non-existent substitute '{sub_sku}'"
                    )
        return self
