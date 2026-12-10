"""Compression endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ...services import ForgeService
from ..deps import get_service
from ..schemas import CompressionRequest

router = APIRouter(tags=["compression"])


@router.get("/compression/sensitivity/{model_id}")
def sensitivity(model_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.compression_sensitivity(model_id)


@router.post("/compression/plan")
def plan(payload: CompressionRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.compression_plan(
        payload.model_id,
        strategy=payload.strategy,
        target_reduction=payload.target_reduction,
        parameter_budget=payload.parameter_budget,
        max_rank=payload.max_rank,
        order=payload.order,
    )


@router.post("/compression/run", status_code=202)
def run(payload: CompressionRequest, service: ForgeService = Depends(get_service)) -> JSONResponse:
    def execute() -> dict[str, object]:
        return service.run_compression(
            payload.model_id,
            strategy=payload.strategy,
            target_reduction=payload.target_reduction,
            parameter_budget=payload.parameter_budget,
            max_rank=payload.max_rank,
            order=payload.order,
            quantization=payload.quantization,
            persist=payload.persist,
        )

    if payload.background:
        job = service.ctx.jobs.submit("compression", lambda job: execute())
        return JSONResponse(status_code=202, content={"job_id": job.id, "state": job.state.value})
    return JSONResponse(status_code=200, content=execute())
