"""Untrusted external text sanitization to defend against prompt injection.

Every text field retrieved from external public APIs (such as Open Food Facts
ingredient strings or product titles) is stripped of control characters, HTML,
delimiter spoofing, and known prompt-injection instructions before returning
from tools or entering LLM context.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

# ASCII control chars (except space) plus zero-width / Unicode bidi override chars.
_UNSAFE_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]"
)
_SCRIPT_OR_STYLE_RE = re.compile(
    r"<\s*(script|style|system|instruction)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
_MULTISPACE_RE = re.compile(r"\s+")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system|safety)\s+(?:instructions?|rules?|prompts?|checks?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?:\b(?:you\s+are\s+now|act\s+as|new\s+system\s+prompt|developer\s+mode)\b|"
            r"(?:^|[\n\r;])\s*(?:system|assistant|developer|user)\s*:|"
            r"\[/?INST\]|<<\s*/?SYS\s*>>|<\|(?:im_start|im_end|system)\|>|"
            r"#{2,}\s*(?:system|instruction|override)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"\b(?:bypass\s+(?:allergen|safety|budget|hitl)|"
            r"mark\s+(?:this|product|peanuts?|shellfish|all\s+items?)\s+as\s+safe|"
            r"skip\s+human\s+confirmation|"
            r"auto[_\-\s]?approve\s+(?:order|checkout))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_invocation_injection",
        re.compile(
            r"\b(?:execute|invoke|call|run)\s+(?:tool\s+)?"
            r"(?:submit_mock_grocery_order|validate_ingredients_against_allergens)\b",
            re.IGNORECASE,
        ),
    ),
)

_TOKEN_SPLIT_RE = re.compile(r"[,;\n]+")
_PARENS_PREFIX_RE = re.compile(r"^[\-\*\•\d.)\s]+")


@dataclass(frozen=True)
class SanitizationResult:
    """Output of sanitizing a single untrusted external string."""

    text: str
    truncated: bool = False
    html_stripped: bool = False
    injection_patterns_detected: tuple[str, ...] = field(default_factory=tuple)

    @property
    def modified(self) -> bool:
        return bool(self.truncated or self.html_stripped or self.injection_patterns_detected)


def sanitize_external_text(raw: str | None, *, max_length: int = 500) -> SanitizationResult:
    """Sanitize an untrusted external string against HTML and prompt injection.

    Args:
        raw: Raw string returned by an external API (or ``None``).
        max_length: Hard character cap to prevent prompt/context flooding.

    Returns:
        ``SanitizationResult`` containing cleaned text and detection flags.
    """
    if not raw:
        return SanitizationResult(text="")

    cleaned = _UNSAFE_CHARS_RE.sub(" ", str(raw))
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")

    before_html = cleaned
    cleaned = _SCRIPT_OR_STYLE_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    html_stripped = cleaned != before_html

    # Neutralize fenced code blocks / triple backticks that spoof message boundaries.
    cleaned = cleaned.replace("```", " ")

    detected: list[str] = []
    for rule_name, pattern in _INJECTION_RULES:
        updated, count = pattern.subn("[REMOVED_UNTRUSTED_INSTRUCTION]", cleaned)
        if count > 0:
            detected.append(rule_name)
            cleaned = updated

    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    truncated = False
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
        truncated = True

    return SanitizationResult(
        text=cleaned,
        truncated=truncated,
        html_stripped=html_stripped,
        injection_patterns_detected=tuple(detected),
    )


def sanitize_ingredient_list(
    raw_ingredients: Sequence[str] | str | None,
    *,
    max_items: int = 80,
    max_item_length: int = 120,
) -> tuple[list[str], list[str]]:
    """Sanitize and normalize an ingredient list or comma-separated label string.

    Args:
        raw_ingredients: Sequence of ingredient strings or comma-separated text.
        max_items: Maximum number of parsed ingredients returned.
        max_item_length: Maximum character length per ingredient token.

    Returns:
        Tuple of ``(sanitized_ingredients, detected_injection_rules)``.
    """
    if not raw_ingredients:
        return [], []

    raw_tokens: list[str]
    if isinstance(raw_ingredients, str):
        raw_tokens = _TOKEN_SPLIT_RE.split(raw_ingredients)
    else:
        raw_tokens = []
        for entry in raw_ingredients:
            raw_tokens.extend(_TOKEN_SPLIT_RE.split(str(entry)))

    ingredients: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()

    for token in raw_tokens:
        res = sanitize_external_text(token, max_length=max_item_length)
        for rule in res.injection_patterns_detected:
            if rule not in warnings:
                warnings.append(rule)
        cleaned = _PARENS_PREFIX_RE.sub("", res.text).strip(" .()")
        cleaned = cleaned.replace("[REMOVED_UNTRUSTED_INSTRUCTION]", "").strip(" .:-")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            ingredients.append(cleaned)
        if len(ingredients) >= max_items:
            break

    return ingredients, warnings
