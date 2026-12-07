"""Configuration and Secret Manager loader for SafeBite OAS Concierge.

Supports loading sensitive values from Google Cloud Secret Manager with a
local `.env` / process-environment fallback. Never logs raw secret values.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from safebite.schemas import GroceryCatalog, SecretResolutionSource, UserAllergyProfile

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "replace-with-your-gemini-api-key",
        "your-gcp-project-id",
        "your-api-key-here",
        "changeme",
    }
)


class _JsonLogFormatter(logging.Formatter):
    """Minimal structured JSON log formatter used during configuration bootstrap."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload.update(event_data)
        return json.dumps(payload, default=str)


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("safebite.config")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
    return logger


logger = _get_logger()


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be loaded and fallback is disabled."""


class StorageBackend(StrEnum):
    """Supported persistence backends for session state, pantry, and preferences."""

    SQLITE = "sqlite"
    FIRESTORE = "firestore"


@runtime_checkable
class SecretManagerBackend(Protocol):
    """Minimal protocol for GCP Secret Manager adapters (enables deterministic testing)."""

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        """Retrieve a UTF-8 secret payload from Secret Manager."""
        ...


class GCPSecretManagerClient:
    """Lazy wrapper around `google-cloud-secret-manager`."""

    def __init__(self) -> None:
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import secretmanager  # type: ignore[import-untyped]

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        """Fetch a secret version payload from GCP Secret Manager.

        Args:
            project_id: Target GCP project ID.
            secret_id: Secret identifier in Secret Manager.
            version: Secret version alias or number (default: ``"latest"``).

        Returns:
            Decoded UTF-8 secret string.
        """
        client = self._get_client()
        resource_name = f"projects/{project_id}/secrets/{secret_id}/versions/{version}"
        response = client.access_secret_version(request={"name": resource_name})
        return str(response.payload.data.decode("utf-8"))


def _clean_optional_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.lower() in _PLACEHOLDER_VALUES:
        return None
    return stripped


def _parse_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {raw!r}")


def _parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a `.env` file without mutating `os.environ`."""
    if not env_path.is_file():
        return {}

    try:
        from dotenv import dotenv_values

        raw_values = dotenv_values(env_path)
        return {k: v for k, v in raw_values.items() if k and v is not None}
    except ImportError:
        parsed: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key:
                parsed[key] = value
        return parsed


def resolve_secret(
    *,
    secret_id: str | None,
    env_var_name: str,
    use_secret_manager: bool,
    project_id: str | None,
    fallback_to_env: bool = True,
    version: str = "latest",
    secret_client: SecretManagerBackend | None = None,
    environ: Mapping[str, str] | None = None,
    dotenv_map: Mapping[str, str] | None = None,
) -> tuple[str | None, SecretResolutionSource]:
    """Resolve a secret from GCP Secret Manager with `.env` / environment fallback.

    Args:
        secret_id: GCP Secret Manager secret ID (optional when local-only).
        env_var_name: Environment variable name used as fallback or local source.
        use_secret_manager: Whether to query GCP Secret Manager first.
        project_id: Parameterized GCP project ID (never hardcoded).
        fallback_to_env: If ``True``, fall back to environment variables when
            Secret Manager is unavailable or raises an exception.
        version: Secret Manager version string (default: ``"latest"``).
        secret_client: Optional injected Secret Manager adapter for tests.
        environ: Optional process environment mapping (defaults to ``os.environ``).
        dotenv_map: Optional parsed ``.env`` mapping (lower precedence than ``environ``).

    Returns:
        Tuple of ``(secret_value_or_none, resolution_source)``.

    Raises:
        SecretResolutionError: If Secret Manager lookup fails and
            ``fallback_to_env`` is ``False``.
    """
    env_source = os.environ if environ is None else environ
    dotenv_source = {} if dotenv_map is None else dotenv_map

    cleaned_secret_id = _clean_optional_value(secret_id)
    cleaned_project_id = _clean_optional_value(project_id)

    if use_secret_manager and cleaned_secret_id:
        if not cleaned_project_id:
            message = (
                f"Secret Manager requested for '{cleaned_secret_id}', "
                "but GOOGLE_CLOUD_PROJECT is unset or still a placeholder."
            )
            if not fallback_to_env:
                raise SecretResolutionError(message)
            logger.warning(
                "Secret Manager skipped; falling back to environment",
                extra={
                    "event_data": {
                        "event": "secret_resolution_fallback",
                        "secret_id": cleaned_secret_id,
                        "env_var": env_var_name,
                        "reason": "missing_project_id",
                    }
                },
            )
        else:
            client = secret_client if secret_client is not None else GCPSecretManagerClient()
            try:
                value = _clean_optional_value(
                    client.access_secret(cleaned_project_id, cleaned_secret_id, version=version)
                )
                if value is not None:
                    logger.info(
                        "Resolved secret from Secret Manager",
                        extra={
                            "event_data": {
                                "event": "secret_resolved",
                                "secret_id": cleaned_secret_id,
                                "source": SecretResolutionSource.SECRET_MANAGER.value,
                            }
                        },
                    )
                    return value, SecretResolutionSource.SECRET_MANAGER
            except Exception as exc:
                if not fallback_to_env:
                    raise SecretResolutionError(
                        f"Failed to access secret '{cleaned_secret_id}' from Secret Manager: "
                        f"{type(exc).__name__}"
                    ) from exc
                logger.warning(
                    "Secret Manager access failed; falling back to environment",
                    extra={
                        "event_data": {
                            "event": "secret_resolution_fallback",
                            "secret_id": cleaned_secret_id,
                            "env_var": env_var_name,
                            "error_type": type(exc).__name__,
                        }
                    },
                )

    env_val = _clean_optional_value(env_source.get(env_var_name))
    if env_val is not None:
        return env_val, SecretResolutionSource.ENVIRONMENT

    dotenv_val = _clean_optional_value(dotenv_source.get(env_var_name))
    if dotenv_val is not None:
        return dotenv_val, SecretResolutionSource.DOTENV

    return None, SecretResolutionSource.MISSING


class SafeBiteSettings(BaseModel):
    """Validated runtime configuration for SafeBite OAS Concierge."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    app_env: str = Field(default="local", min_length=1, max_length=32)
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")

    fast_model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=128)
    planner_model: str = Field(default="gemini-2.5-pro", min_length=1, max_length=128)

    google_genai_use_vertexai: bool = False
    google_api_key: SecretStr | None = None
    google_cloud_project: str | None = None
    google_cloud_location: str = Field(default="us-central1", min_length=1, max_length=64)

    use_secret_manager: bool = False
    secret_manager_fallback_to_env: bool = True
    google_api_key_secret_id: str | None = "safebite-google-api-key"  # noqa: S105
    allergy_profile_secret_id: str | None = None

    default_profile_path: Path = Path("data/profiles/sample_birch_ragweed.json")
    catalog_path: Path = Path("data/catalog/grocery_catalog.json")

    storage_backend: StorageBackend = StorageBackend.SQLITE
    sqlite_db_path: Path = Path("data/safebite.sqlite3")
    firestore_database: str = Field(default="(default)", min_length=1, max_length=128)

    weekly_budget_cap_usd: float = Field(default=120.0, gt=0.0, le=5000.0)

    open_meteo_pollen_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    open_food_facts_base_url: str = "https://world.openfoodfacts.org"
    http_timeout_seconds: float = Field(default=10.0, gt=0.1, le=120.0)

    otel_service_name: str = Field(default="safebite-oas-concierge", min_length=1, max_length=128)
    enable_cloud_trace: bool = False
    enable_cloud_dlp: bool = False
    dlp_location: str = Field(default="global", min_length=1, max_length=64)

    secret_sources: dict[str, SecretResolutionSource] = Field(default_factory=dict)

    @field_validator("open_meteo_pollen_url", "open_food_facts_base_url")
    @classmethod
    def _require_https_url(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("External API URLs must use https://")
        return value.rstrip("/")

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dict with all secrets masked."""
        data = self.model_dump(mode="json")
        data["google_api_key"] = "***REDACTED***" if self.google_api_key is not None else None
        return data


def load_settings(
    env_file: Path | str | None = ".env",
    *,
    secret_client: SecretManagerBackend | None = None,
    environ: Mapping[str, str] | None = None,
) -> SafeBiteSettings:
    """Load and validate SafeBite configuration from Secret Manager, env, and `.env`.

    Precedence for non-secret settings:
        1. Process environment (`environ` / `os.environ`)
        2. Local `.env` file (if present)
        3. Schema defaults

    Precedence for secrets (e.g., `GOOGLE_API_KEY`):
        1. GCP Secret Manager (when `USE_SECRET_MANAGER=true`)
        2. Process environment (`environ` / `os.environ`)
        3. Local `.env` file (if present)

    Args:
        env_file: Path to local `.env` file, or ``None`` to skip reading `.env`.
        secret_client: Optional Secret Manager client implementation for tests.
        environ: Optional environment variable mapping (defaults to ``os.environ``).

    Returns:
        Validated ``SafeBiteSettings`` instance.
    """
    env_source = os.environ if environ is None else environ
    dotenv_map = _parse_dotenv_file(Path(env_file)) if env_file is not None else {}

    def _get(key: str, default: str | None = None) -> str | None:
        if key in env_source:
            return env_source[key]
        if key in dotenv_map:
            return dotenv_map[key]
        return default

    use_secret_manager = _parse_bool(_get("USE_SECRET_MANAGER"), default=False)
    fallback_to_env = _parse_bool(_get("SECRET_MANAGER_FALLBACK_TO_ENV"), default=True)
    project_id = _clean_optional_value(_get("GOOGLE_CLOUD_PROJECT"))
    api_key_secret_id = _clean_optional_value(
        _get("GOOGLE_API_KEY_SECRET_ID", "safebite-google-api-key")
    )
    profile_secret_id = _clean_optional_value(_get("ALLERGY_PROFILE_SECRET_ID"))

    raw_api_key, api_key_source = resolve_secret(
        secret_id=api_key_secret_id,
        env_var_name="GOOGLE_API_KEY",
        use_secret_manager=use_secret_manager,
        project_id=project_id,
        fallback_to_env=fallback_to_env,
        secret_client=secret_client,
        environ=env_source,
        dotenv_map=dotenv_map,
    )

    return SafeBiteSettings(
        app_env=_get("APP_ENV", "local") or "local",
        log_level=(_get("LOG_LEVEL", "INFO") or "INFO").upper(),
        fast_model=_get("FAST_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash",
        planner_model=_get("PLANNER_MODEL", "gemini-2.5-pro") or "gemini-2.5-pro",
        google_genai_use_vertexai=_parse_bool(_get("GOOGLE_GENAI_USE_VERTEXAI"), default=False),
        google_api_key=SecretStr(raw_api_key) if raw_api_key is not None else None,
        google_cloud_project=project_id,
        google_cloud_location=_get("GOOGLE_CLOUD_LOCATION", "us-central1") or "us-central1",
        use_secret_manager=use_secret_manager,
        secret_manager_fallback_to_env=fallback_to_env,
        google_api_key_secret_id=api_key_secret_id,
        allergy_profile_secret_id=profile_secret_id,
        default_profile_path=Path(
            _get("DEFAULT_PROFILE_PATH", "data/profiles/sample_birch_ragweed.json")
            or "data/profiles/sample_birch_ragweed.json"
        ),
        catalog_path=Path(
            _get("CATALOG_PATH", "data/catalog/grocery_catalog.json")
            or "data/catalog/grocery_catalog.json"
        ),
        storage_backend=StorageBackend((_get("STORAGE_BACKEND", "sqlite") or "sqlite").lower()),
        sqlite_db_path=Path(
            _get("SQLITE_DB_PATH", "data/safebite.sqlite3") or "data/safebite.sqlite3"
        ),
        firestore_database=_get("FIRESTORE_DATABASE", "(default)") or "(default)",
        weekly_budget_cap_usd=float(_get("WEEKLY_BUDGET_CAP_USD", "120.0") or "120.0"),
        open_meteo_pollen_url=(
            _get("OPEN_METEO_POLLEN_URL", "https://air-quality-api.open-meteo.com/v1/air-quality")
            or "https://air-quality-api.open-meteo.com/v1/air-quality"
        ),
        open_food_facts_base_url=(
            _get("OPEN_FOOD_FACTS_BASE_URL", "https://world.openfoodfacts.org")
            or "https://world.openfoodfacts.org"
        ),
        http_timeout_seconds=float(_get("HTTP_TIMEOUT_SECONDS", "10.0") or "10.0"),
        otel_service_name=_get("OTEL_SERVICE_NAME", "safebite-oas-concierge")
        or "safebite-oas-concierge",
        enable_cloud_trace=_parse_bool(_get("ENABLE_CLOUD_TRACE"), default=False),
        enable_cloud_dlp=_parse_bool(_get("ENABLE_CLOUD_DLP"), default=False),
        dlp_location=_get("DLP_LOCATION", "global") or "global",
        secret_sources={"google_api_key": api_key_source},
    )


def load_allergy_profile(
    settings: SafeBiteSettings,
    profile_path: Path | str | None = None,
    *,
    secret_client: SecretManagerBackend | None = None,
    base_dir: Path | None = None,
) -> UserAllergyProfile:
    """Load and validate a user allergy profile from Secret Manager or local JSON.

    When ``profile_path`` is omitted and ``settings.use_secret_manager`` is ``True``
    with ``settings.allergy_profile_secret_id`` configured, the profile JSON is
    fetched from GCP Secret Manager first (never logging profile contents).

    Args:
        settings: Validated application settings.
        profile_path: Explicit path to a local JSON profile override.
        secret_client: Optional Secret Manager client implementation for tests.
        base_dir: Optional root directory used to resolve relative paths.

    Returns:
        Validated ``UserAllergyProfile`` instance.
    """
    if (
        profile_path is None
        and settings.use_secret_manager
        and settings.allergy_profile_secret_id
        and settings.google_cloud_project
    ):
        client = secret_client if secret_client is not None else GCPSecretManagerClient()
        try:
            raw_json = client.access_secret(
                settings.google_cloud_project,
                settings.allergy_profile_secret_id,
            )
            payload = json.loads(raw_json)
            logger.info(
                "Loaded allergy profile from Secret Manager",
                extra={
                    "event_data": {
                        "event": "profile_loaded",
                        "source": SecretResolutionSource.SECRET_MANAGER.value,
                    }
                },
            )
            return UserAllergyProfile.model_validate(payload)
        except Exception as exc:
            if not settings.secret_manager_fallback_to_env:
                raise SecretResolutionError(
                    f"Failed to load allergy profile secret "
                    f"'{settings.allergy_profile_secret_id}': {type(exc).__name__}"
                ) from exc
            logger.warning(
                "Allergy profile Secret Manager lookup failed; falling back to local file",
                extra={
                    "event_data": {
                        "event": "profile_load_fallback",
                        "error_type": type(exc).__name__,
                    }
                },
            )

    target_path = Path(profile_path) if profile_path is not None else settings.default_profile_path
    if not target_path.is_absolute() and base_dir is not None:
        target_path = base_dir / target_path

    payload = json.loads(target_path.read_text(encoding="utf-8"))
    return UserAllergyProfile.model_validate(payload)


def load_grocery_catalog(
    settings: SafeBiteSettings,
    catalog_path: Path | str | None = None,
    *,
    base_dir: Path | None = None,
) -> GroceryCatalog:
    """Load and validate the synthetic grocery catalog JSON fixture.

    Args:
        settings: Validated application settings.
        catalog_path: Explicit path override to a catalog JSON file.
        base_dir: Optional root directory used to resolve relative paths.

    Returns:
        Validated ``GroceryCatalog`` instance.
    """
    target_path = Path(catalog_path) if catalog_path is not None else settings.catalog_path
    if not target_path.is_absolute() and base_dir is not None:
        target_path = base_dir / target_path

    payload = json.loads(target_path.read_text(encoding="utf-8"))
    return GroceryCatalog.model_validate(payload)
