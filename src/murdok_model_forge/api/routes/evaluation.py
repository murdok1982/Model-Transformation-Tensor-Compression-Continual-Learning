"""Evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...evaluation.runner import EvaluationConfig
from ...services import ForgeService
from ..deps import get_service
from ..schemas import EvaluationRequest

router = APIRouter(tags=["evaluation"])


@router.post("/evaluation/run")
def run_evaluation(
    payload: EvaluationRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    if payload.quick or payload.suites is None:
        config = service._eval_config(quick=payload.quick)
    else:
        base = service._eval_config(quick=False)
        config = EvaluationConfig(
            suites=tuple(payload.suites),
            calibration_texts=base.calibration_texts,
            max_length=base.max_length,
            batch_size=base.batch_size,
            max_new_tokens=base.max_new_tokens,
            capability_domains=base.capability_domains,
        )
    report = service.evaluate_model(
        payload.model_id, config=config, reference_id=payload.reference_id
    )
    return report.model_dump(mode="json")
