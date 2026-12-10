"""Model registry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from ...services import ForgeService
from ..deps import get_service
from ..schemas import ConfirmRequest, ImportRequest

router = APIRouter(tags=["models"])


@router.get("/models")
def list_models(service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return [record.model_dump(mode="json") for record in service.list_models()]


@router.post("/models/import", status_code=status.HTTP_201_CREATED)
def import_model(
    payload: ImportRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    record = service.import_model(payload.path, name=payload.name, copy_files=payload.copy_files)
    return record.model_dump(mode="json")


@router.get("/models/{model_id}")
def get_model(model_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.get_model(model_id).model_dump(mode="json")


@router.get("/models/{model_id}/inspect")
def inspect_model(model_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.inspect(model_id)


@router.get("/models/{model_id}/evaluations")
def evaluations(model_id: str, service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return [report.model_dump(mode="json") for report in service.registry.evaluations(model_id)]


@router.get("/models/{model_id}/transformations")
def transformations(
    model_id: str, service: ForgeService = Depends(get_service)
) -> list[dict[str, object]]:
    return [
        record.model_dump(mode="json") for record in service.registry.transformations(model_id)
    ]


@router.get("/models/{model_id}/checkpoints")
def checkpoints(model_id: str, service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return [record.model_dump(mode="json") for record in service.registry.checkpoints(model_id)]


@router.delete("/models/{model_id}")
def delete_model(
    model_id: str,
    payload: ConfirmRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    service.delete_model(model_id, confirm=payload.confirm)
    return {"deleted": model_id}
