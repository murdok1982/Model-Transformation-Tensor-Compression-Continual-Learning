"""Inference endpoints, including token streaming."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from ...inference.engine import compare_models, stream_generate
from ...services import ForgeService
from ..deps import get_service
from ..schemas import CompareRequest, GenerateRequest

router = APIRouter(tags=["inference"])


@router.post("/inference/generate")
def generate(payload: GenerateRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    result = service.inference(
        payload.model_id,
        payload.prompt,
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
        seed=payload.seed,
    )
    return result.to_dict()


@router.post("/inference/compare")
def compare(payload: CompareRequest, service: ForgeService = Depends(get_service)) -> dict[str, object]:
    models = {}
    for model_id in payload.model_ids:
        loaded = service.load_record(service.get_model(model_id))
        models[model_id] = (loaded.model, loaded.tokenizer)
    result = compare_models(
        models,
        payload.prompt,
        max_new_tokens=payload.max_new_tokens,
    )
    return result.to_dict()


@router.post("/inference/stream")
def stream(payload: GenerateRequest, service: ForgeService = Depends(get_service)) -> StreamingResponse:
    loaded = service.load_record(service.get_model(payload.model_id))

    def events() -> Iterator[str]:
        try:
            for chunk in stream_generate(
                loaded.model,
                loaded.tokenizer,
                payload.prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_p=payload.top_p,
                seed=payload.seed,
            ):
                yield f"data: {json.dumps(chunk.to_dict())}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': type(exc).__name__})}\n\n"

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)
