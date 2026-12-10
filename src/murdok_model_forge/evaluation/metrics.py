"""Perplexity, KL divergence and agreement metrics with explicit references."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PerplexityResult:
    perplexity: float
    mean_nll: float
    tokens: int
    batches: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "perplexity": self.perplexity,
            "mean_nll": self.mean_nll,
            "tokens": self.tokens,
            "batches": self.batches,
        }


@dataclass(frozen=True)
class KLResult:
    kl_mean: float
    kl_max: float
    tokens: int
    agreement: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "kl_mean": self.kl_mean,
            "kl_max": self.kl_max,
            "tokens": self.tokens,
            "agreement": self.agreement,
        }


def token_batches(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 4,
) -> list[dict[str, torch.Tensor]]:
    if not texts:
        return []
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        batches.append(
            {
                "input_ids": encoded["input_ids"].to(torch.long),
                "attention_mask": encoded["attention_mask"].to(torch.long),
            }
        )
    return batches


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def batch_nll(model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> tuple[float, int]:
    """Sum of next-token NLL and number of scored tokens for one batch."""
    moved = _move(batch, device)
    input_ids = moved["input_ids"]
    mask = moved["attention_mask"]
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=mask)
        logits = outputs.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        valid = mask[:, 1:].bool()
        if valid.sum() == 0:
            return 0.0, 0
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape(targets.shape)
        total = float(losses[valid].sum().item())
        return total, int(valid.sum().item())


def perplexity_from_nll(total_nll: float, tokens: int) -> PerplexityResult:
    if tokens <= 0:
        return PerplexityResult(perplexity=float("nan"), mean_nll=float("nan"), tokens=0, batches=0)
    mean_nll = total_nll / tokens
    return PerplexityResult(
        perplexity=math.exp(min(mean_nll, 50.0)),
        mean_nll=mean_nll,
        tokens=tokens,
        batches=0,
    )


def perplexity(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device | None = None,
    max_length: int = 128,
    batch_size: int = 4,
) -> PerplexityResult:
    device = device or next(model.parameters()).device
    batches = token_batches(tokenizer, texts, max_length=max_length, batch_size=batch_size)
    total = 0.0
    tokens = 0
    for batch in batches:
        batch_total, batch_tokens = batch_nll(model, batch, device)
        total += batch_total
        tokens += batch_tokens
    result = perplexity_from_nll(total, tokens)
    return PerplexityResult(
        perplexity=result.perplexity,
        mean_nll=result.mean_nll,
        tokens=tokens,
        batches=len(batches),
    )


def kl_divergence(
    reference: nn.Module,
    candidate: nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    device: torch.device | None = None,
) -> KLResult:
    """Mean per-token ``KL(p_ref || p_cand)`` and top-1 agreement."""
    device = device or next(reference.parameters()).device
    total_kl = 0.0
    max_kl = 0.0
    tokens = 0
    agreement = 0
    for batch in batches:
        moved = _move(batch, device)
        input_ids = moved["input_ids"]
        mask = moved["attention_mask"]
        with torch.inference_mode():
            ref_logits = reference(input_ids=input_ids, attention_mask=mask).logits.float()
            cand_logits = candidate(input_ids=input_ids, attention_mask=mask).logits.float()
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
            cand_log_probs = F.log_softmax(cand_logits, dim=-1)
            kl = (ref_log_probs.exp() * (ref_log_probs - cand_log_probs)).sum(dim=-1)
            valid = mask.bool()
            if kl.shape != valid.shape:
                raise ValueError("Unexpected logit/mask shape mismatch during KL.")
            values = kl[valid]
            if values.numel() == 0:
                continue
            total_kl += float(values.sum().item())
            max_kl = max(max_kl, float(values.max().item()))
            tokens += int(values.numel())
            agreement += int((ref_logits.argmax(-1)[valid] == cand_logits.argmax(-1)[valid]).sum().item())
    if tokens == 0:
        return KLResult(kl_mean=float("nan"), kl_max=float("nan"), tokens=0, agreement=0.0)
    return KLResult(
        kl_mean=total_kl / tokens,
        kl_max=max_kl,
        tokens=tokens,
        agreement=agreement / tokens,
    )


def forward_latency_ms(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device | None = None,
    warmup: int = 1,
    iterations: int = 3,
) -> float:
    """Median wall-clock latency of a forward pass on fixed input IDs."""
    device = device or next(model.parameters()).device
    moved = _move(batch, device)
    model.eval()
    with torch.inference_mode():
        for _ in range(max(1, warmup)):
            model(**moved)
        timings: list[float] = []
        for _ in range(max(1, iterations)):
            start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            if start is not None:
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                model(**moved)
                end.record()
                torch.cuda.synchronize()
                timings.append(start.elapsed_time(end))
            else:
                import time

                began = time.perf_counter()
                model(**moved)
                timings.append((time.perf_counter() - began) * 1000.0)
    timings.sort()
    return timings[len(timings) // 2]


__all__ = [
    "KLResult",
    "PerplexityResult",
    "batch_nll",
    "forward_latency_ms",
    "kl_divergence",
    "perplexity",
    "perplexity_from_nll",
    "token_batches",
]
