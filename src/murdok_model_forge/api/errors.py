"""API error mapping: stable codes, no stack traces."""

from __future__ import annotations

import traceback
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..core.errors import ForgeError
from ..core.redaction import redact_mapping


def error_payload(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, **extra}}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ForgeError)
    async def _forge_error(request: Request, exc: ForgeError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content={"error": exc.to_dict()})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields = [
            {
                "loc": ".".join(str(part) for part in error.get("loc", ())),
                "message": str(error.get("msg", "invalid")),
                "type": str(error.get("type", "validation_error")),
            }
            for error in exc.errors()[:20]
        ]
        return JSONResponse(
            status_code=422,
            content=error_payload("VALIDATION_ERROR", "Request payload is invalid.", fields=fields),
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content=error_payload(
                "INTERNAL_ERROR",
                "An unexpected error occurred. No internal details are exposed.",
            ),
        )


def redacted_error(exc: BaseException) -> dict[str, Any]:
    return redact_mapping({"code": type(exc).__name__, "message": str(exc)})


__all__ = ["error_payload", "install_error_handlers", "redacted_error"]
