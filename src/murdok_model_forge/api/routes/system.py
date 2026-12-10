"""System, dashboard, jobs, audit and capability discovery."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ...ablation.profiles import PRESETS
from ...compression.quantization import PROMISED_FORMATS, SUPPORTED_MODES
from ...compression.strategies import list_strategies
from ...continual.anchors import ANCHOR_CATEGORIES
from ...continual.verifier import VerifierRegistry
from ...core.config import ForgeSettings
from ...core.contracts import utc_now
from ...services import ForgeContext, ForgeService
from ..deps import get_context, get_service

router = APIRouter(tags=["system"])


@router.get("/system")
def system_info(context: ForgeContext = Depends(get_context)) -> dict[str, object]:
    settings = context.settings
    return {
        "name": "MURDOK MODEL FORGE",
        "version": "0.1.0",
        "hardware": context.hardware.to_public(),
        "device_mode": settings.device,
        "dtype": settings.dtype,
        "storage_root": str(context.paths.root),
        "network_enabled": settings.allow_network,
        "code_verifier_enabled": settings.enable_code_verifier,
        "profiles": {name: profile.model_dump() for name, profile in PRESETS.items()},
        "strategies": list_strategies(),
        "anchor_categories": list(ANCHOR_CATEGORIES),
        "verifiers": VerifierRegistry(enable_code=settings.enable_code_verifier).names(),
        "quantization_modes": list(SUPPORTED_MODES),
        "artifact_formats": list(PROMISED_FORMATS),
        "not_available": ["gguf", "awq", "gptq", "tensorrt"],
    }


@router.get("/dashboard")
def dashboard(service: ForgeService = Depends(get_service)) -> dict[str, object]:
    result = service.dashboard()
    result["generated_at"] = utc_now().isoformat()
    return result


@router.get("/jobs")
def jobs(service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return [job.model_dump(mode="json") for job in service.ctx.jobs.list()]


@router.get("/jobs/{job_id}")
def job(job_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    record = service.ctx.jobs.get(job_id)
    if record is None:
        from ...core.errors import NotFoundError

        raise NotFoundError(f"Job not found: {job_id}")
    return record.model_dump(mode="json")


@router.delete("/jobs/{job_id}")
def cancel_job(job_id: str, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    service.ctx.jobs.cancel(job_id)
    return {"cancelled": job_id}


@router.get("/audit")
def audit(
    limit: int = Query(default=50, ge=1, le=500),
    service: ForgeService = Depends(get_service),
) -> list[dict[str, object]]:
    return service.audit.recent(limit)


@router.get("/strategies")
def strategies() -> list[dict[str, object]]:
    return list_strategies()


@router.get("/settings")
def settings_public(context: ForgeContext = Depends(get_context)) -> dict[str, object]:
    settings: ForgeSettings = context.settings
    return {
        "device": settings.device,
        "dtype": settings.dtype,
        "api_host": settings.api_host,
        "api_port": settings.api_port,
        "network_enabled": settings.allow_network,
        "code_verifier_enabled": settings.enable_code_verifier,
        "thresholds": settings.thresholds.model_dump(),
        "cors_origins": settings.cors_origins,
        "paths": {
            "root": str(context.paths.root),
            "models": str(context.paths.models),
            "exports": str(context.paths.exports),
            "checkpoints": str(context.paths.checkpoints),
            "memory": str(context.paths.memory),
        },
    }
