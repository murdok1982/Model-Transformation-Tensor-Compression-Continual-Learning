"""Redaction of secrets and sensitive paths from logs and error payloads."""

from __future__ import annotations

import re
from typing import Any

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b(sk-[A-Za-z0-9]{16,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<![A-Za-z0-9])/(?:home|Users|root|tmp|run|mnt|media)/[^\s\"']+"), "[REDACTED_PATH]"),
    (
        re.compile(r"\b[A-Za-z]:\\[^\s\"']+"),
        "[REDACTED_PATH]",
    ),
)

_PROMPT_KEYS = {"prompt", "text", "input", "completion", "response", "candidate", "content"}


def redact_text(text: str, *, max_length: int = 500) -> str:
    """Redact secrets, emails and absolute paths; cap the length."""
    value = text
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    value = value.replace("\x00", "")
    if len(value) > max_length:
        value = value[:max_length] + "…"
    return value


def redact_mapping(value: Any, *, depth: int = 0) -> Any:
    """Recursively redact a JSON-like structure and drop prompt-like fields."""
    if depth > 6:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key.lower() in _PROMPT_KEYS:
                cleaned[key] = "[REDACTED_PROMPT]"
            else:
                cleaned[str(key)] = redact_mapping(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_mapping(item, depth=depth + 1) for item in value[:100]]
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def safe_exception(exc: BaseException, *, max_length: int = 500) -> str:
    """First line of an exception, redacted. Never returns a stack trace."""
    first = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
    return redact_text(first, max_length=max_length)


__all__ = ["redact_mapping", "redact_text", "safe_exception"]
