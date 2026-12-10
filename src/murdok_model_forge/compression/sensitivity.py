"""Layer sensitivity profiling for compression planning.

The score is a deterministic heuristic, not a claim of exact loss sensitivity:

* spectral flatness (how much energy is spread across directions),
* normalised weight scale,
* optional activation RMS multiplier when a calibration profile is available.

Flat, high-energy layers are harder to truncate and receive higher ranks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..core.errors import NumericalError


@dataclass(frozen=True)
class LayerSensitivity:
    name: str
    out_features: int
    in_features: int
    parameters: int
    weight_norm: float
    top_singular_share: float
    effective_rank: float
    suggested_rank_99: int
    activation_rms: float | None
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "out_features": self.out_features,
            "in_features": self.in_features,
            "parameters": self.parameters,
            "weight_norm": self.weight_norm,
            "top_singular_share": self.top_singular_share,
            "effective_rank": self.effective_rank,
            "suggested_rank_99": self.suggested_rank_99,
            "activation_rms": self.activation_rms,
            "score": self.score,
        }


def _svd_summary(weight: torch.Tensor, sample_limit: int = 64) -> tuple[torch.Tensor, bool]:
    rows, cols = weight.shape
    if min(rows, cols) <= sample_limit:
        return torch.linalg.svdvals(weight.float().cpu()), True
    # Deterministic randomized range finder for large matrices (no extra deps).
    generator = torch.Generator().manual_seed(1234)
    omega = torch.randn(cols, sample_limit, generator=generator, dtype=torch.float32)
    sample = weight.float().cpu() @ omega
    q, _ = torch.linalg.qr(sample)
    small = q.T @ weight.float().cpu()
    return torch.linalg.svdvals(small), False


def profile_layer(
    name: str,
    weight: torch.Tensor,
    *,
    activation_rms: float | None = None,
) -> LayerSensitivity:
    if weight.dim() != 2:
        raise NumericalError("Sensitivity profiling requires 2-D weights.")
    values, exact = _svd_summary(weight)
    values = values[values > 0]
    if values.numel() == 0:
        return LayerSensitivity(
            name=name,
            out_features=int(weight.shape[0]),
            in_features=int(weight.shape[1]),
            parameters=int(weight.numel()),
            weight_norm=0.0,
            top_singular_share=0.0,
            effective_rank=1.0,
            suggested_rank_99=1,
            activation_rms=activation_rms,
            score=0.0,
        )
    energy = values**2
    total = float(energy.sum().item())
    shares = energy / total
    top_share = float(shares[0].item())
    entropy = float(-(shares * torch.log(shares.clamp_min(1e-12))).sum().item())
    effective_rank = float(torch.exp(torch.tensor(entropy)).item())
    cumulative = torch.cumsum(shares, dim=0)
    rank_99 = int(torch.searchsorted(cumulative, torch.tensor(0.99)).item()) + 1
    # Normalise by the observed spectrum length (randomised samples cover less).
    observed = int(values.numel())
    flatness = 1.0 - top_share
    capacity = min(weight.shape) if exact else observed
    spread = min(1.0, effective_rank / max(capacity, 1))
    weight_scale = float(weight.norm().item()) / max(1.0, weight.numel() ** 0.5)
    scale_factor = 1.0 / (1.0 + weight_scale) if weight_scale > 0 else 1.0
    activation_factor = 1.0 if activation_rms is None else max(0.05, min(5.0, activation_rms))
    score = (0.55 * flatness + 0.30 * spread + 0.15 * scale_factor) * activation_factor
    return LayerSensitivity(
        name=name,
        out_features=int(weight.shape[0]),
        in_features=int(weight.shape[1]),
        parameters=int(weight.numel()),
        weight_norm=float(weight.norm().item()),
        top_singular_share=top_share,
        effective_rank=effective_rank,
        suggested_rank_99=min(rank_99, capacity),
        activation_rms=activation_rms,
        score=max(0.0, score),
    )


def profile_model(
    model: nn.Module,
    *,
    activation_rms: dict[str, float] | None = None,
    include: set[str] | None = None,
) -> list[LayerSensitivity]:
    results: list[LayerSensitivity] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if include is not None and name not in include:
            continue
        if module.weight.dim() != 2:
            continue
        rms = None if activation_rms is None else activation_rms.get(name)
        results.append(profile_layer(name, module.weight.detach(), activation_rms=rms))
    results.sort(key=lambda item: (-item.score, item.name))
    return results


def normalise_scores(entries: list[LayerSensitivity]) -> list[LayerSensitivity]:
    if not entries:
        return []
    values = [entry.score for entry in entries]
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return entries
    return [
        LayerSensitivity(
            name=entry.name,
            out_features=entry.out_features,
            in_features=entry.in_features,
            parameters=entry.parameters,
            weight_norm=entry.weight_norm,
            top_singular_share=entry.top_singular_share,
            effective_rank=entry.effective_rank,
            suggested_rank_99=entry.suggested_rank_99,
            activation_rms=entry.activation_rms,
            score=0.1 + 0.9 * (entry.score - low) / (high - low),
        )
        for entry in entries
    ]


__all__ = ["LayerSensitivity", "normalise_scores", "profile_layer", "profile_model"]
