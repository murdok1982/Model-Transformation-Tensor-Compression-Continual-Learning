"""Unified pipeline runner exposed as a background job."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ...core.contracts import JobRecord
from ...services import ForgeService
from ..deps import get_service
from ..schemas import PipelineRequest

router = APIRouter(tags=["pipeline"])

STAGES: dict[str, dict[str, Any]] = {
    "evaluate": {
        "label": "Evaluate",
        "description": "Measure perplexity, capability and safety signals.",
        "requires": [],
    },
    "ablate": {
        "label": "Abliteration",
        "description": "Estimate a controlled direction, transform residual writers and gate the result.",
        "requires": ["INSPECTED"],
    },
    "compress": {
        "label": "Compression",
        "description": "Plan ranks by sensitivity and replace planned linears with MPO layers.",
        "requires": ["INSPECTED", "ABLITERATED"],
    },
    "recover": {
        "label": "Quality recovery",
        "description": "Distil the candidate against its parent.",
        "requires": ["COMPRESSED"],
    },
    "export": {
        "label": "Export",
        "description": "Write an immutable manifest and artifact.",
        "requires": ["VALIDATED", "CONSOLIDATED"],
    },
}


def _run_pipeline(service: ForgeService, payload: PipelineRequest, job: JobRecord) -> dict[str, Any]:
    current_model = payload.model_id
    results: list[dict[str, Any]] = []
    failed = False
    for index, stage in enumerate(payload.stages):
        service.ctx.jobs.progress(job.id, index / max(1, len(payload.stages)), stage.name)
        try:
            if stage.name == "evaluate":
                config: dict[str, Any] = dict(stage.config)
                report = service.evaluate_model(
                    current_model,
                    reference_id=config.get("reference_id"),
                )
                result = {
                    "accepted": True,
                    "report": report.model_dump(mode="json"),
                    "model_id": current_model,
                }
            elif stage.name == "ablate":
                config = dict(stage.config)
                result = service.run_ablation(
                    current_model,
                    profile=str(config.get("profile", "BALANCED")),
                )
                candidate = result.get("candidate")
                if result.get("accepted") and isinstance(candidate, dict):
                    current_model = str(candidate.get("model_id", current_model))
            elif stage.name == "compress":
                config = dict(stage.config)
                result = service.run_compression(
                    current_model,
                    strategy=str(config.get("strategy", "BALANCED")),
                    quantization=str(config.get("quantization", "none")),
                )
                candidate = result.get("candidate")
                if result.get("accepted") and isinstance(candidate, dict):
                    current_model = str(candidate.get("model_id", current_model))
            elif stage.name == "recover":
                config = dict(stage.config)
                result = service.recover(
                    current_model,
                    steps=int(config.get("steps", 8)),
                )
                candidate = result.get("candidate")
                if result.get("accepted") and isinstance(candidate, dict):
                    current_model = str(candidate.get("model_id", current_model))
            elif stage.name == "export":
                config = dict(stage.config)
                result = service.export(
                    current_model,
                    representation=str(config.get("representation", "auto")),
                )
            else:  # pragma: no cover - schema constrains names
                raise ValueError(f"Unknown stage: {stage.name}")
            accepted = bool(result.get("accepted", stage.name == "export"))
            results.append({"stage": stage.name, "accepted": accepted, "result": result})
            if not accepted:
                failed = True
                if not payload.continue_on_error:
                    break
        except Exception as exc:
            failed = True
            from ...core.redaction import safe_exception

            results.append(
                {
                    "stage": stage.name,
                    "accepted": False,
                    "error": {"message": safe_exception(exc), "type": type(exc).__name__},
                }
            )
            if not payload.continue_on_error:
                break
    service.ctx.jobs.progress(job.id, 1.0, "completed")
    return {
        "model_id": payload.model_id,
        "final_model_id": current_model,
        "failed": failed,
        "stages": results,
    }


@router.get("/pipeline/stages")
def stages() -> dict[str, Any]:
    return STAGES


@router.post("/pipeline/run", status_code=202)
def run_pipeline(
    payload: PipelineRequest,
    service: ForgeService = Depends(get_service),
) -> JSONResponse:
    job = service.ctx.jobs.submit(
        "pipeline",
        lambda job_record: _run_pipeline(service, payload, job_record),
    )
    return JSONResponse(status_code=202, content={"job_id": job.id, "state": job.state.value})
