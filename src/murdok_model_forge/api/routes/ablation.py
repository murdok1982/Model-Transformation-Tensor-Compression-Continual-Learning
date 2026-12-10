"""Ablation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ...ablation.profiles import PRESETS
from ...services import ForgeService
from ..deps import get_service
from ..schemas import AblationRequest

router = APIRouter(tags=["ablation"])


@router.get("/ablation/profiles")
def profiles() -> dict[str, object]:
    return {name: profile.model_dump() for name, profile in PRESETS.items()}


@router.post("/ablation/analyze")
def analyze(
    payload: AblationRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    analysis, record, _loaded = service.analyze_ablation(
        payload.model_id,
        profile=payload.profile,
        overrides=payload.overrides,
        positive_prompts=payload.positive_prompts,
        negative_prompts=payload.negative_prompts,
    )
    return {
        "model_id": record.model_id,
        "analysis": analysis.to_public(),
        "method": {
            "direction": "difference_in_means_per_layer",
            "selection": "held_out_auc_then_separation",
            "orthogonalization": "W <- W - scale * R R^T W",
            "prompts_persisted": False,
        },
    }


@router.post("/ablation/run", status_code=202)
def run(
    payload: AblationRequest,
    service: ForgeService = Depends(get_service),
) -> JSONResponse:
    def execute() -> dict[str, object]:
        return service.run_ablation(
            payload.model_id,
            profile=payload.profile,
            overrides=payload.overrides,
            positive_prompts=payload.positive_prompts,
            negative_prompts=payload.negative_prompts,
        )

    if payload.background:
        job = service.ctx.jobs.submit("ablation", lambda job: execute())
        return JSONResponse(status_code=202, content={"job_id": job.id, "state": job.state.value})
    return JSONResponse(status_code=200, content=execute())
