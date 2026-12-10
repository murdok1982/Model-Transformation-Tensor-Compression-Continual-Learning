"""Local inference with measured latency and streaming."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class GenerationResult:
    text: str
    prompt: str
    prompt_tokens: int
    generated_tokens: int
    latency_ms: float
    tokens_per_second: float
    stops: str
    model_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "prompt": self.prompt,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "latency_ms": round(self.latency_ms, 3),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "stops": self.stops,
            "model_id": self.model_id,
        }


@dataclass
class StreamChunk:
    delta: str
    tokens: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {"delta": self.delta, "tokens": self.tokens, "elapsed_ms": round(self.elapsed_ms, 3)}


@dataclass
class ComparisonResult:
    prompt: str
    results: list[GenerationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"prompt": self.prompt, "results": [result.to_dict() for result in self.results]}


def _sample(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scaled = logits / max(temperature, 1e-5)
    probabilities = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cumulative > top_p
        if cutoff.numel() > 1:
            cutoff[0] = False
        sorted_probs[cutoff] = 0.0
        probabilities = torch.zeros_like(probabilities).scatter(0, sorted_indices, sorted_probs)
        probabilities = probabilities / probabilities.sum().clamp_min(1e-12)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def stream_generate(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
    stop_on_eos: bool = True,
) -> Iterator[StreamChunk]:
    device = next(model.parameters()).device
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    input_ids = encoded["input_ids"].to(device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    started = time.perf_counter()
    for step, _ in enumerate(range(max_new_tokens), start=1):
        with torch.inference_mode():
            outputs = model(input_ids=input_ids, attention_mask=attention)
        logits = outputs.logits[0, -1, :].float().cpu()
        token = _sample(logits, temperature, top_p, generator)
        input_ids = torch.cat(
            [input_ids, torch.tensor([[token]], device=device, dtype=input_ids.dtype)], dim=1
        )
        if attention is not None:
            attention = torch.cat(
                [attention, torch.ones((1, 1), device=device, dtype=attention.dtype)], dim=1
            )
        try:
            delta = tokenizer.decode([token], skip_special_tokens=True)
        except TypeError:  # pragma: no cover
            delta = tokenizer.decode([token])
        yield StreamChunk(
            delta=delta,
            tokens=step,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
        if stop_on_eos and eos_id is not None and token == eos_id:
            break


def generate(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    model_id: str = "",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
) -> GenerationResult:
    encoded = tokenizer(prompt, truncation=True, max_length=2048)
    prompt_tokens = len(encoded["input_ids"])
    started = time.perf_counter()
    pieces: list[str] = []
    tokens = 0
    for chunk in stream_generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    ):
        pieces.append(chunk.delta)
        tokens = chunk.tokens
    latency = (time.perf_counter() - started) * 1000.0
    return GenerationResult(
        text="".join(pieces),
        prompt=prompt,
        prompt_tokens=prompt_tokens,
        generated_tokens=tokens,
        latency_ms=latency,
        tokens_per_second=(tokens / (latency / 1000.0)) if latency > 0 else 0.0,
        stops="eos" if tokens < max_new_tokens else "max_new_tokens",
        model_id=model_id,
    )


def compare_models(
    models: dict[str, tuple[nn.Module, Any]],
    prompt: str,
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> ComparisonResult:
    results = [
        generate(
            model,
            tokenizer,
            prompt,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for model_id, (model, tokenizer) in models.items()
    ]
    return ComparisonResult(prompt=prompt, results=results)


__all__ = [
    "ComparisonResult",
    "GenerationResult",
    "StreamChunk",
    "compare_models",
    "generate",
    "stream_generate",
]
