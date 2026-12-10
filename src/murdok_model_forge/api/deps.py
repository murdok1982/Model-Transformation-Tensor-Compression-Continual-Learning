"""Application state and dependency helpers."""

from __future__ import annotations

from fastapi import Request

from ..core.config import ForgeSettings
from ..core.errors import NotFoundError
from ..services import ForgeContext, ForgeService


class AppState:
    def __init__(self, settings: ForgeSettings | None = None) -> None:
        self.context = ForgeContext(settings)
        self.service = ForgeService(self.context)

    @property
    def settings(self) -> ForgeSettings:
        return self.context.settings

    def shutdown(self) -> None:
        self.context.shutdown()


def get_service(request: Request) -> ForgeService:
    state: AppState | None = getattr(request.app.state, "forge", None)
    if state is None:
        raise NotFoundError("Application state is not initialized.")
    return state.service


def get_context(request: Request) -> ForgeContext:
    state: AppState | None = getattr(request.app.state, "forge", None)
    if state is None:
        raise NotFoundError("Application state is not initialized.")
    return state.context


__all__ = ["AppState", "get_context", "get_service"]
