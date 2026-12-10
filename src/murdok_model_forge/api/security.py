"""HTTP hardening: security headers, optional token, CORS, body limits."""

from __future__ import annotations

import hmac
import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ..core.config import ForgeSettings

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self' data:; "
        "connect-src 'self' http://localhost:5173 http://127.0.0.1:5173; "
        "frame-ancestors 'self'; base-uri 'self'; form-action 'self'"
    ),
}

_PUBLIC_PATHS = {"/api/health", "/openapi.json", "/docs", "/redoc", "/docs/oauth2-redirect"}


class SecurityMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: Any,
        settings: ForgeSettings,
        max_body_bytes: int = 2 * 1024 * 1024,
        requests_per_minute: int = 600,
    ) -> None:
        super().__init__(app)
        self.settings = settings
        self.max_body_bytes = max_body_bytes
        self.requests_per_minute = requests_per_minute
        self._hits: dict[str, list[float]] = {}

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if path.startswith("/api") and path not in _PUBLIC_PATHS:
            now = time.monotonic()
            client = request.client.host if request.client else "local"
            bucket = self._hits.setdefault(client, [])
            bucket[:] = [stamp for stamp in bucket if now - stamp < 60.0]
            if len(bucket) >= self.requests_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "code": "RATE_LIMITED",
                            "message": "Too many requests from this client.",
                        }
                    },
                    headers={**SECURITY_HEADERS, "Retry-After": "60"},
                )
            bucket.append(now)
            content_length = request.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > self.max_body_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"error": {"code": "PAYLOAD_TOO_LARGE", "message": "Request body is too large."}},
                    headers=SECURITY_HEADERS,
                )
            if self.settings.api_token:
                header = request.headers.get("authorization", "")
                scheme, _, token = header.partition(" ")
                if scheme.lower() != "bearer" or not hmac.compare_digest(
                    token, self.settings.api_token
                ):
                    return JSONResponse(
                        status_code=401,
                        content={
                            "error": {
                                "code": "UNAUTHORIZED",
                                "message": "A valid local API token is required.",
                            }
                        },
                        headers=SECURITY_HEADERS,
                    )
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        return response


def cors_origins(settings: ForgeSettings) -> list[str]:
    return list(settings.cors_origins)


__all__ = ["SECURITY_HEADERS", "SecurityMiddleware", "cors_origins"]
