"""FastAPI application factory and server entry point."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

from ..core.config import ForgeSettings, check_settings, default_settings
from .deps import AppState
from .errors import install_error_handlers
from .routes import (
    ablation,
    artifacts,
    compression,
    continual,
    evaluation,
    inference,
    models,
    pipeline,
    system,
)
from .security import SecurityMiddleware, cors_origins


def _web_dist() -> Path:
    env = os.environ.get("FORGE_WEB_DIST")
    if env:
        return Path(env)
    repository_root = Path(__file__).resolve().parents[3]
    return repository_root / "apps" / "web" / "dist"


class SPAStaticFiles(StaticFiles):
    """Serve the Vite build and fall back to index.html for client routes."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404:
                return await super().get_response("index.html", scope)
            raise


def create_app(settings: ForgeSettings | None = None) -> FastAPI:
    settings = settings or default_settings()
    check_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.forge = AppState(settings)
        try:
            yield
        finally:
            app.state.forge.shutdown()

    app = FastAPI(
        title="MURDOK MODEL FORGE",
        version="0.1.0",
        description=(
            "Model transformation, tensor compression and continual learning. "
            "Local-first; no telemetry."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(settings),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )
    app.add_middleware(SecurityMiddleware, settings=settings)
    install_error_handlers(app)

    for module in (
        system,
        models,
        evaluation,
        ablation,
        compression,
        continual,
        artifacts,
        inference,
        pipeline,
    ):
        app.include_router(module.router, prefix="/api")

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, object]:
        state: AppState = app.state.forge
        return {
            "status": "ok",
            "version": "0.1.0",
            "hardware": state.context.hardware.to_public(),
            "storage_ready": state.context.paths.root.exists(),
        }

    dist = _web_dist()
    if dist.exists():
        app.mount("/", SPAStaticFiles(directory=str(dist), html=True), name="web")

    return app


app = create_app()


def run() -> None:
    import uvicorn

    settings = default_settings()
    uvicorn.run(
        "murdok_model_forge.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level="info",
    )


__all__ = ["app", "create_app", "run"]
