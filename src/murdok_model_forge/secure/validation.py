"""Secure local storage helpers: token checks and manifest limits."""

from __future__ import annotations

import hmac

from fastapi import Request

from ..core.config import ForgeSettings
from ..core.errors import AuthenticationError, ValidationError


def verify_token(request: Request, settings: ForgeSettings) -> None:
    """Enforce an optional local bearer token using constant-time comparison."""
    if not settings.api_token:
        return
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token, settings.api_token):
        raise AuthenticationError("A valid local API token is required.")


def validate_model_reference(value: str, *, max_length: int = 512) -> str:
    """Validate a model path or id supplied through the API."""
    if not value or not value.strip():
        raise ValidationError("Model reference cannot be empty.")
    if len(value) > max_length:
        raise ValidationError("Model reference is too long.")
    if "\x00" in value:
        raise ValidationError("Model reference contains a null byte.")
    return value.strip()


__all__ = ["validate_model_reference", "verify_token"]
