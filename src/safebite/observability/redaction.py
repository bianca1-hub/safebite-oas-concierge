"""PII/PHI redaction middleware with Cloud DLP adapter and local regex fallback.

Scrubs names, emails, phone numbers, street addresses, IDs, dates of birth,
secrets, and personal health notes before data is written to logs or memory.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# Sensitive keys whose string values are masked automatically during structured redaction.
_SECRET_KEY_TOKENS = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "token",
        "password",
        "passwd",
        "authorization",
        "credential",
        "private_key",
    }
)

_HEALTH_NOTE_KEY_TOKENS = frozenset(
    {
        "personal_health_notes",
        "health_notes",
        "health_note",
        "medical_notes",
        "medical_history",
        "diagnosis",
        "medication",
        "medications",
        "symptoms",
        "clinical_notes",
        "epipen_notes",
    }
)

_PII_KEY_TOKENS = frozenset(
    {
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "street_address",
        "home_address",
        "mailing_address",
        "delivery_address",
        "address",
        "full_name",
        "patient_name",
        "person_name",
        "persona_name",
        "dob",
        "date_of_birth",
        "ssn",
        "mrn",
        "medical_record_number",
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MRN_RE = re.compile(
    r"\b(?:MRN|medical[_\s-]?record(?:\s+number)?)\s*[:#\-]?\s*[A-Z0-9\-]{4,16}\b",
    re.I,
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
)
_ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z0-9][A-Za-z0-9.\-']*(?:\s+[A-Za-z0-9.\-']+){0,4}\s+"
    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Court|Ct|Way|Place|Pl|"
    r"Parkway|Pkwy|Circle|Cir|Terrace|Ter)\.?"
    r"(?:\s*,?\s*(?:Apt|Apartment|Suite|Ste|Unit|#)\s*[A-Za-z0-9\-]+)?"
    r"(?:\s*,\s*[A-Za-z .'-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?\b",
    re.IGNORECASE,
)
_DOB_RE = re.compile(
    r"\b(?:dob|date\s+of\s+birth|born(?:\s+on)?)\s*[:=\-]?\s*"
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
_LABELED_NAME_RE = re.compile(
    r"\b(my\s+name\s+is|patient(?:\s+name)?|full\s+name|name|deliver\s+to|recipient|"
    r"contact|signed\s+by|dr\.?)\s*[:=\-]?\s*"
    r"([A-Z][a-z'’\-]+(?:\s+[A-Z][a-z'’\-]+){1,2})\b"
)
_HEALTH_NOTE_RE = re.compile(
    r"\b(?:health\s+notes?|medical\s+notes?|personal\s+notes?|diagnosed\s+with|"
    r"prescribed\s+(?:an?\s+)?epipen|epipen\s+(?:dose|prescription)|"
    r"taking\s+(?:daily\s+)?(?:cetirizine|loratadine|fexofenadine|diphenhydramine|"
    r"antihistamines?|zyrtec|claritin|allegra|benadryl)|"
    r"hospitalized\s+(?:for|with)|anaphylaxis\s+episode\s+on)\s*[:=\-]?\s*"
    r"(?:(?!\.(?:\s|$))[^;\n]){0,180}",
    re.IGNORECASE,
)


@runtime_checkable
class DLPBackend(Protocol):
    """Minimal protocol for a Google Cloud DLP de-identification adapter."""

    def deidentify_text(self, project_id: str, location: str, text: str) -> str:
        """Return de-identified text with PII/PHI entities replaced."""
        ...


class CloudDLPAdapter:
    """Lazy wrapper around `google.cloud.dlp_v2.DlpServiceClient`."""

    DEFAULT_INFO_TYPES: tuple[str, ...] = (
        "PERSON_NAME",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "STREET_ADDRESS",
        "DATE_OF_BIRTH",
        "MEDICAL_RECORD_NUMBER",
        "US_SOCIAL_SECURITY_NUMBER",
    )

    def __init__(self, info_types: Sequence[str] | None = None) -> None:
        self._info_types = tuple(info_types) if info_types is not None else self.DEFAULT_INFO_TYPES
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import dlp_v2  # type: ignore[import-untyped]

            self._client = dlp_v2.DlpServiceClient()
        return self._client

    def deidentify_text(self, project_id: str, location: str, text: str) -> str:
        """Call Cloud DLP `deidentify_content` using `replace_with_info_type_config`."""
        if not text:
            return text
        client = self._get_client()
        parent = f"projects/{project_id}/locations/{location}"
        inspect_config = {"info_types": [{"name": t} for t in self._info_types]}
        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {
                        "primitive_transformation": {
                            "replace_with_info_type_config": {},
                        }
                    }
                ]
            }
        }
        response = client.deidentify_content(
            request={
                "parent": parent,
                "inspect_config": inspect_config,
                "deidentify_config": deidentify_config,
                "item": {"value": text},
            }
        )
        return str(response.item.value)


@dataclass
class RedactionStats:
    """Counters summarizing redactions performed without storing raw PII."""

    replacements: int = 0
    cloud_dlp_calls: int = 0
    cloud_dlp_fallbacks: int = 0


@dataclass
class PIIRedactionMiddleware:
    """Redacts PII and PHI via optional Cloud DLP plus deterministic regex fallback.

    Defense-in-depth design: when Cloud DLP is enabled, its output is ALSO passed
    through deterministic local regex patterns so synthetic personal health notes,
    caller-supplied names, and sensitive dict keys are always scrubbed even if
    Cloud DLP is unavailable or misses custom note phrases.
    """

    enable_cloud_dlp: bool = False
    project_id: str | None = None
    dlp_location: str = "global"
    dlp_client: DLPBackend | None = None
    stats: RedactionStats = field(default_factory=RedactionStats)

    def _apply_cloud_dlp(self, text: str) -> str:
        if not (self.enable_cloud_dlp and self.project_id):
            return text
        client = self.dlp_client if self.dlp_client is not None else CloudDLPAdapter()
        try:
            self.stats.cloud_dlp_calls += 1
            return client.deidentify_text(self.project_id, self.dlp_location, text)
        except Exception:
            # Never raise from logging/redaction middleware; fall back to local rules.
            self.stats.cloud_dlp_fallbacks += 1
            return text

    def _sub(self, pattern: re.Pattern[str], replacement: str, text: str) -> str:
        updated, count = pattern.subn(replacement, text)
        self.stats.replacements += count
        return updated

    def redact_text(self, text: str, *, known_names: Sequence[str] = ()) -> str:
        """Scrub PII/PHI entities from a single string.

        Args:
            text: Input text that may contain PII or personal health notes.
            known_names: Optional exact names (e.g., active persona name) to redact.

        Returns:
            Sanitized string with sensitive entities replaced by typed placeholders.
        """
        if not text:
            return text

        result = self._apply_cloud_dlp(text)

        # Redact caller-supplied names first (longest first to avoid partial matches).
        sorted_names = sorted(
            {n.strip() for n in known_names if n and len(n.strip()) >= 2},
            key=len,
            reverse=True,
        )
        for raw_name in sorted_names:
            name_pattern = re.compile(rf"(?<!\w){re.escape(raw_name)}(?!\w)", re.IGNORECASE)
            result = self._sub(name_pattern, "[REDACTED_NAME]", result)

        result = self._sub(_EMAIL_RE, "[REDACTED_EMAIL]", result)
        result = self._sub(_SSN_RE, "[REDACTED_ID]", result)
        result = self._sub(_MRN_RE, "[REDACTED_ID]", result)
        result = self._sub(_DOB_RE, "[REDACTED_DOB]", result)
        result = self._sub(_HEALTH_NOTE_RE, "[REDACTED_HEALTH_NOTE]", result)
        result = self._sub(_ADDRESS_RE, "[REDACTED_ADDRESS]", result)
        result = self._sub(_PHONE_RE, "[REDACTED_PHONE]", result)

        def _replace_labeled_name(match: re.Match[str]) -> str:
            self.stats.replacements += 1
            prefix = match.group(1)
            return f"{prefix}: [REDACTED_NAME]"

        result = _LABELED_NAME_RE.sub(_replace_labeled_name, result)
        return result

    def redact_value(
        self,
        value: Any,
        *,
        key_hint: str | None = None,
        known_names: Sequence[str] = (),
    ) -> Any:
        """Recursively redact PII/PHI across dicts, lists, tuples, and strings.

        Args:
            value: Arbitrary JSON-like object to redact.
            key_hint: Optional enclosing dict key name for field-level redaction.
            known_names: Optional names to scrub wherever they appear.

        Returns:
            Deep-copied structure with sensitive values redacted.
        """
        normalized_key = key_hint.strip().lower() if key_hint else ""
        if normalized_key:
            if any(tok in normalized_key for tok in _SECRET_KEY_TOKENS):
                if isinstance(value, bool):
                    return value
                if value is not None:
                    self.stats.replacements += 1
                    return "[REDACTED_SECRET]"
                return None
            if normalized_key in _HEALTH_NOTE_KEY_TOKENS:
                if value is not None and value != "":
                    self.stats.replacements += 1
                    return "[REDACTED_HEALTH_NOTE]"
                return value
            if normalized_key in _PII_KEY_TOKENS:
                if value is not None and value != "":
                    self.stats.replacements += 1
                    return "[REDACTED_PII]"
                return value

        if isinstance(value, str):
            return self.redact_text(value, known_names=known_names)
        if isinstance(value, Mapping):
            return {
                str(k): self.redact_value(v, key_hint=str(k), known_names=known_names)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.redact_value(item, known_names=known_names) for item in value]
        if isinstance(value, tuple):
            return [self.redact_value(item, known_names=known_names) for item in value]
        return value
