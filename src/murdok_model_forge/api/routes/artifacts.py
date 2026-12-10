"""Artifact endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...services import ForgeService
from ..deps import get_service
from ..schemas import ExportRequest

router = APIRouter(tags=["artifacts"])


@router.get("/artifacts")
def list_artifacts(service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return [manifest.model_dump(mode="json") for manifest in service.list_artifacts()]


@router.post("/artifacts/export")
def export(
    payload: ExportRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    representation = "dense" if payload.representation == "auto" else payload.representation
    return service.export(
        payload.model_id,
        representation=representation,
        quantization=payload.quantization,
    )


@router.get("/artifacts/{artifact_id}/verify")
def verify(artifact_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.verify_artifact(artifact_id)
