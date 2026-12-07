"""Unit tests for Secret Manager and environment configuration loading."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from safebite.config import (
    SecretResolutionError,
    StorageBackend,
    load_allergy_profile,
    load_settings,
)
from safebite.schemas import SecretResolutionSource

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeSecretManagerClient:
    """Deterministic in-memory stand-in for GCP Secret Manager."""

    def __init__(self, secrets: dict[tuple[str, str], str] | None = None, *, fail: bool = False):
        self._secrets = secrets or {}
        self._fail = fail
        self.calls: list[tuple[str, str, str]] = []

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        self.calls.append((project_id, secret_id, version))
        if self._fail:
            raise PermissionError("Simulated Secret Manager permission denied")
        key = (project_id, secret_id)
        if key not in self._secrets:
            raise KeyError(f"Secret not found: {key}")
        return self._secrets[key]


def test_load_settings_defaults_without_env_file() -> None:
    settings = load_settings(env_file=None, environ={})
    assert settings.app_env == "local"
    assert settings.fast_model == "gemini-2.5-flash"
    assert settings.planner_model == "gemini-2.5-pro"
    assert settings.storage_backend == StorageBackend.SQLITE
    assert settings.weekly_budget_cap_usd == 120.0
    assert settings.google_api_key is None
    assert settings.google_cloud_project is None
    assert settings.secret_sources["google_api_key"] == SecretResolutionSource.MISSING


def test_load_settings_treats_placeholders_as_unset() -> None:
    settings = load_settings(env_file=REPO_ROOT / ".env.example", environ={})
    assert settings.google_api_key is None
    assert settings.google_cloud_project is None
    assert settings.secret_sources["google_api_key"] == SecretResolutionSource.MISSING


def test_load_settings_dotenv_and_process_env_precedence(tmp_path: Path) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "APP_ENV=staging",
                "FAST_MODEL=gemini-2.5-flash-lite",
                "GOOGLE_API_KEY=dotenv-synthetic-token",
                "WEEKLY_BUDGET_CAP_USD=95.50",
            ]
        ),
        encoding="utf-8",
    )

    from_dotenv = load_settings(env_file=dotenv_file, environ={})
    assert from_dotenv.app_env == "staging"
    assert from_dotenv.fast_model == "gemini-2.5-flash-lite"
    assert from_dotenv.weekly_budget_cap_usd == 95.50
    assert from_dotenv.google_api_key is not None
    assert from_dotenv.google_api_key.get_secret_value() == "dotenv-synthetic-token"
    assert from_dotenv.secret_sources["google_api_key"] == SecretResolutionSource.DOTENV

    overridden = load_settings(
        env_file=dotenv_file,
        environ={
            "APP_ENV": "ci",
            "GOOGLE_API_KEY": "env-override-token",
        },
    )
    assert overridden.app_env == "ci"
    assert overridden.google_api_key is not None
    assert overridden.google_api_key.get_secret_value() == "env-override-token"
    assert overridden.secret_sources["google_api_key"] == SecretResolutionSource.ENVIRONMENT


def test_load_settings_prefers_secret_manager_and_masks_secret_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_value = "synthetic-sm-token-do-not-log"
    fake_client = _FakeSecretManagerClient(
        secrets={("demo-project-123", "safebite-google-api-key"): secret_value}
    )

    with caplog.at_level(logging.INFO, logger="safebite.config"):
        settings = load_settings(
            env_file=None,
            secret_client=fake_client,
            environ={
                "USE_SECRET_MANAGER": "true",
                "GOOGLE_CLOUD_PROJECT": "demo-project-123",
                "GOOGLE_API_KEY": "fallback-env-token",
            },
        )

    assert settings.google_api_key is not None
    assert settings.google_api_key.get_secret_value() == secret_value
    assert settings.secret_sources["google_api_key"] == SecretResolutionSource.SECRET_MANAGER
    assert fake_client.calls == [("demo-project-123", "safebite-google-api-key", "latest")]

    # Ensure secrets are never leaked in representations, diagnostics, or logs
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    safe_dict = settings.to_safe_dict()
    assert safe_dict["google_api_key"] == "***REDACTED***"
    assert secret_value not in json.dumps(safe_dict)
    assert secret_value not in caplog.text


def test_secret_manager_falls_back_to_env_when_enabled() -> None:
    failing_client = _FakeSecretManagerClient(fail=True)
    settings = load_settings(
        env_file=None,
        secret_client=failing_client,
        environ={
            "USE_SECRET_MANAGER": "true",
            "SECRET_MANAGER_FALLBACK_TO_ENV": "true",
            "GOOGLE_CLOUD_PROJECT": "demo-project-123",
            "GOOGLE_API_KEY": "local-fallback-token",
        },
    )
    assert settings.google_api_key is not None
    assert settings.google_api_key.get_secret_value() == "local-fallback-token"
    assert settings.secret_sources["google_api_key"] == SecretResolutionSource.ENVIRONMENT


def test_secret_manager_raises_when_fallback_disabled() -> None:
    failing_client = _FakeSecretManagerClient(fail=True)
    with pytest.raises(SecretResolutionError, match="safebite-google-api-key"):
        load_settings(
            env_file=None,
            secret_client=failing_client,
            environ={
                "USE_SECRET_MANAGER": "true",
                "SECRET_MANAGER_FALLBACK_TO_ENV": "false",
                "GOOGLE_CLOUD_PROJECT": "demo-project-123",
                "GOOGLE_API_KEY": "unused-fallback-token",
            },
        )


def test_non_https_external_api_url_rejected() -> None:
    with pytest.raises(ValidationError, match="https://"):
        load_settings(
            env_file=None,
            environ={"OPEN_METEO_POLLEN_URL": "http://insecure.example.com/pollen"},
        )


def test_non_positive_budget_cap_rejected() -> None:
    with pytest.raises(ValidationError):
        load_settings(env_file=None, environ={"WEEKLY_BUDGET_CAP_USD": "0"})


def test_load_allergy_profile_from_secret_manager() -> None:
    sample_json = (REPO_ROOT / "data/profiles/sample_birch_ragweed.json").read_text(
        encoding="utf-8"
    )
    fake_client = _FakeSecretManagerClient(
        secrets={("demo-project-123", "user-oas-profile"): sample_json}
    )
    settings = load_settings(
        env_file=None,
        secret_client=fake_client,
        environ={
            "USE_SECRET_MANAGER": "true",
            "GOOGLE_CLOUD_PROJECT": "demo-project-123",
            "ALLERGY_PROFILE_SECRET_ID": "user-oas-profile",
        },
    )

    profile = load_allergy_profile(settings, secret_client=fake_client, base_dir=REPO_ROOT)
    assert profile.profile_id == "sample_birch_ragweed"
    assert profile.is_synthetic is True
    assert ("demo-project-123", "user-oas-profile", "latest") in fake_client.calls


def test_load_allergy_profile_secret_manager_falls_back_to_local_file() -> None:
    failing_client = _FakeSecretManagerClient(fail=True)
    settings = load_settings(
        env_file=None,
        secret_client=failing_client,
        environ={
            "USE_SECRET_MANAGER": "true",
            "SECRET_MANAGER_FALLBACK_TO_ENV": "true",
            "GOOGLE_CLOUD_PROJECT": "demo-project-123",
            "ALLERGY_PROFILE_SECRET_ID": "user-oas-profile",
        },
    )
    profile = load_allergy_profile(settings, secret_client=failing_client, base_dir=REPO_ROOT)
    assert profile.profile_id == "sample_birch_ragweed"
