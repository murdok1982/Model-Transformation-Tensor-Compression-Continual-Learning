"""Continual learning endpoints (CS-CLM)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...services import ForgeService
from ..deps import get_service
from ..schemas import ExperienceRequest, FisherRequest, RollbackRequest, SleepRequest, WakeRequest

router = APIRouter(tags=["continual"])


@router.get("/continual/memory")
def memory(service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.memory_stats()


@router.get("/continual/anchors")
def anchors(service: ForgeService = Depends(get_service)) -> list[dict[str, object]]:
    return service.anchor_list()


@router.post("/continual/experience")
def add_experience(
    payload: ExperienceRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    return service.add_experience(
        task=payload.task,
        candidate=payload.candidate,
        reward=payload.reward,
        domain=payload.domain,
    )


@router.post("/continual/wake")
def wake(payload: WakeRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.wake(
        payload.model_id,
        group_size=payload.group_size,
        max_new_tokens=payload.max_new_tokens,
    )


@router.post("/continual/sleep")
def sleep(payload: SleepRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.sleep(
        payload.model_id,
        rank=payload.rank,
        epochs=payload.epochs,
        learning_rate=payload.learning_rate,
        trim_quantile=payload.trim_quantile,
        merge_eta=payload.merge_eta,
        ogd_rank=payload.ogd_rank,
        max_steps=payload.max_steps,
    )


@router.post("/continual/fisher")
def fisher(payload: FisherRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    return service.compute_fisher(payload.model_id, rank=payload.rank)


@router.post("/continual/rollback")
def rollback(
    payload: RollbackRequest,
    service: ForgeService = Depends(get_service),
) -> dict[str, object]:
    return service.rollback(payload.model_id, checkpoint_id=payload.checkpoint_id)
