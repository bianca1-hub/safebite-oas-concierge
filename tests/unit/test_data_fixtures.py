"""Unit tests validating Phase 1 synthetic data fixtures and compliance guards."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from safebite.config import load_allergy_profile, load_grocery_catalog, load_settings
from safebite.schemas import (
    OASPreparationPolicy,
    PreparationState,
    PrimaryAllergenAction,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sample_birch_ragweed_profile_validates_strictly() -> None:
    settings = load_settings(env_file=None, environ={})
    profile = load_allergy_profile(settings, base_dir=REPO_ROOT)

    assert profile.is_synthetic is True
    assert profile.profile_id == "sample_birch_ragweed"
    assert profile.medical_disclaimer_acknowledged is True
    assert "not provide medical advice" in profile.disclaimer.lower()

    pollen_ids = {p.pollen_id for p in profile.pollen_sensitivities}
    assert {"birch", "ragweed"}.issubset(pollen_ids)

    allergen_ids = {a.allergen_id for a in profile.primary_allergens}
    assert {"peanuts", "shellfish"}.issubset(allergen_ids)
    assert all(
        a.policy_action == PrimaryAllergenAction.HARD_BLOCK for a in profile.primary_allergens
    )

    oas_by_food = {item.food_id: item for item in profile.oas_cross_reactivities}
    assert oas_by_food["apple"].raw_policy == OASPreparationPolicy.AVOID
    assert oas_by_food["apple"].cooked_policy == OASPreparationPolicy.CONDITIONAL_HITL
    assert oas_by_food["celery"].cooked_policy == OASPreparationPolicy.AVOID
    assert oas_by_food["chamomile"].pollen_trigger == "ragweed"


def test_synthetic_grocery_catalog_integrity_and_coverage() -> None:
    settings = load_settings(env_file=None, environ={})
    catalog = load_grocery_catalog(settings, base_dir=REPO_ROOT)

    assert catalog.is_synthetic is True
    assert catalog.currency == "USD"
    assert len(catalog.items) >= 30

    by_sku = {item.sku: item for item in catalog.items}

    # Every out-of-stock item must offer at least one in-stock substitute SKU
    out_of_stock = [item for item in catalog.items if not item.in_stock]
    assert len(out_of_stock) >= 2
    for item in out_of_stock:
        assert item.substitute_skus, f"Out-of-stock SKU {item.sku} needs substitutes"
        assert any(by_sku[sub].in_stock for sub in item.substitute_skus)

    # Confirm test fixtures cover primary allergens, cooked OAS items, hidden celery, & low-OAS
    assert any("peanuts" in item.allergen_tags for item in catalog.items)
    assert any("shellfish" in item.allergen_tags for item in catalog.items)
    assert any(
        "birch" in item.pollen_cross_reactivity
        and item.preparation_state == PreparationState.COOKED
        for item in catalog.items
    )
    assert any("celery" in item.ingredients and item.category == "pantry" for item in catalog.items)
    assert any("low-oas" in item.dietary_tags and item.in_stock for item in catalog.items)


def test_gitignore_enforces_required_security_patterns() -> None:
    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_patterns = {
        ".env",
        "*.local.json",
        "*.db",
        "*.sqlite*",
        "terraform.tfstate*",
        "terraform.tfvars",
        "__pycache__/",
    }
    missing = required_patterns - gitignore_lines
    assert not missing, f"Missing required .gitignore entries: {sorted(missing)}"


def test_env_example_contains_no_real_secret_patterns() -> None:
    content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    suspicious_patterns = [
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"sk-[0-9A-Za-z]{20,}",
        r"ghp_[0-9A-Za-z]{20,}",
        r"-----BEGIN [A-Z ]+ PRIVATE KEY-----",
    ]
    for pattern in suspicious_patterns:
        assert re.search(pattern, content) is None


def test_pyproject_uses_permissive_license_and_valid_toml() -> None:
    raw_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    parsed = tomllib.loads(raw_text)
    assert parsed["project"]["license"]["text"] == "Apache-2.0"
    assert len(parsed["project"]["dependencies"]) > 0
    for dep in parsed["project"]["dependencies"]:
        assert "agpl" not in dep.lower()
