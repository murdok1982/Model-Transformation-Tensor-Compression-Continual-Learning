"""Typed error hierarchy for MURDOK MODEL FORGE.

Every error carries a stable machine-readable ``code``; the API maps codes to
HTTP statuses without leaking stack traces or filesystem paths.
"""

from __future__ import annotations

from typing import Any


class ForgeError(Exception):
    """Base error with a stable code and an optional operator hint."""

    code = "FORGE_ERROR"
    http_status = 500

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.context = context or {}

    def to_dict(self) -> dict[str, Any]:
        """Return the public, redacted representation used by API/CLI."""
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        if self.context:
            payload["context"] = {k: v for k, v in self.context.items() if _is_safe(v)}
        return payload


def _is_safe(value: Any) -> bool:
    if isinstance(value, (int, float, bool)) or value is None:
        return True
    if isinstance(value, str):
        return len(value) <= 300
    return False


class ConfigError(ForgeError):
    code = "CONFIG_INVALID"
    http_status = 422


class ValidationError(ForgeError):
    code = "VALIDATION_ERROR"
    http_status = 422


class NotFoundError(ForgeError):
    code = "NOT_FOUND"
    http_status = 404


class ConflictError(ForgeError):
    code = "CONFLICT"
    http_status = 409


class IntegrityError(ForgeError):
    code = "INTEGRITY_ERROR"
    http_status = 409


class StateTransitionError(ForgeError):
    code = "INVALID_STATE_TRANSITION"
    http_status = 409


class UnsupportedArchitectureError(ForgeError):
    code = "UNSUPPORTED_ARCHITECTURE"
    http_status = 422


class UnsafeCheckpointError(ForgeError):
    code = "UNSAFE_CHECKPOINT"
    http_status = 422


class ModelLoadError(ForgeError):
    code = "MODEL_LOAD_ERROR"
    http_status = 422


class QuantizedModelError(ForgeError):
    code = "QUANTIZED_MODEL_UNSUPPORTED"
    http_status = 422


class NumericalError(ForgeError):
    code = "NUMERICAL_ERROR"
    http_status = 422


class ShapeError(NumericalError):
    code = "INVALID_TENSOR_SHAPE"


class DtypeError(NumericalError):
    code = "DTYPE_MISMATCH"


class DirectionError(NumericalError):
    code = "DEGENERATE_DIRECTION"


class GateError(ForgeError):
    code = "QUALITY_GATE_REJECTED"
    http_status = 409


class ResourceError(ForgeError):
    code = "INSUFFICIENT_RESOURCES"
    http_status = 507


class SecurityError(ForgeError):
    code = "SECURITY_VIOLATION"
    http_status = 403


class PathTraversalError(SecurityError):
    code = "PATH_OUTSIDE_ROOT"
    http_status = 400


class AuthenticationError(ForgeError):
    code = "UNAUTHORIZED"
    http_status = 401


class NotAvailableError(ForgeError):
    code = "NOT_AVAILABLE"
    http_status = 501


class EmptyMemoryError(ForgeError):
    code = "EMPTY_MEMORY"
    http_status = 409


__all__ = [
    "AuthenticationError",
    "ConfigError",
    "ConflictError",
    "DirectionError",
    "DtypeError",
    "EmptyMemoryError",
    "ForgeError",
    "GateError",
    "IntegrityError",
    "ModelLoadError",
    "NotAvailableError",
    "NotFoundError",
    "NumericalError",
    "PathTraversalError",
    "QuantizedModelError",
    "ResourceError",
    "SecurityError",
    "ShapeError",
    "StateTransitionError",
    "UnsafeCheckpointError",
    "UnsupportedArchitectureError",
    "ValidationError",
]
