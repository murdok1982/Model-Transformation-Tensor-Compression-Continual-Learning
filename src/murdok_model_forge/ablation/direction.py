"""Per-layer direction estimation with held-out AUC."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ..core.errors import ConfigError, DirectionError


@dataclass(frozen=True)
class SplitIndices:
    train: tuple[int, ...]
    heldout: tuple[int, ...]

    @property
    def has_heldout(self) -> bool:
        return bool(self.heldout)


@dataclass(frozen=True)
class LayerScore:
    layer: int
    auc: float
    auc_train: float
    separation: float
    direction_norm: float
    projection_positive: float
    projection_negative: float
    n_train: int
    n_heldout: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "auc": round(self.auc, 6),
            "auc_train": round(self.auc_train, 6),
            "separation": round(self.separation, 6),
            "direction_norm": round(self.direction_norm, 8),
            "projection_positive": round(self.projection_positive, 6),
            "projection_negative": round(self.projection_negative, 6),
            "n_train": self.n_train,
            "n_heldout": self.n_heldout,
        }


@dataclass(frozen=True)
class DirectionResult:
    directions: dict[int, torch.Tensor] = field(repr=False)
    scores: tuple[LayerScore, ...]
    selected_layer: int
    split: SplitIndices
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_layer": self.selected_layer,
            "scores": [score.to_dict() for score in self.scores],
            "split": {"n_train": len(self.split.train), "n_heldout": len(self.split.heldout)},
            "warnings": list(self.warnings),
        }


def split_indices(count: int, eval_fraction: float, seed: int) -> SplitIndices:
    if count < 1:
        raise ConfigError("Cannot split an empty set.")
    if not 0.0 <= eval_fraction < 1.0:
        raise ConfigError("eval_fraction must be in [0, 1).")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(count, generator=generator).tolist()
    heldout_count = round(count * eval_fraction)
    heldout_count = max(1, min(heldout_count, count - 1)) if count >= 4 else 0
    heldout = tuple(sorted(permutation[:heldout_count]))
    train = tuple(sorted(permutation[heldout_count:]))
    return SplitIndices(train=train, heldout=heldout)


def binary_auc(positive: torch.Tensor, negative: torch.Tensor) -> float:
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("AUC requires at least one sample per class.")
    total = positive.numel() * negative.numel()
    if total <= 4_000_000:
        differences = positive.reshape(-1, 1) - negative.reshape(1, -1)
        wins = (differences > 0).to(torch.float64)
        ties = (differences == 0).to(torch.float64)
        return float((wins + 0.5 * ties).mean().item())
    wins_total = 0.0
    ties_total = 0.0
    chunk_size = max(1, 4_000_000 // max(1, negative.numel()))
    for start in range(0, positive.numel(), chunk_size):
        chunk = positive[start : start + chunk_size]
        differences = chunk.reshape(-1, 1) - negative.reshape(1, -1)
        wins_total += float((differences > 0).sum().item())
        ties_total += float((differences == 0).sum().item())
    return (wins_total + 0.5 * ties_total) / total


def _subset(tensor: torch.Tensor, indices: tuple[int, ...]) -> torch.Tensor:
    if not indices:
        return tensor
    return tensor.index_select(0, torch.tensor(indices, dtype=torch.long))


def estimate_directions(
    positive: dict[int, torch.Tensor],
    negative: dict[int, torch.Tensor],
    *,
    eval_fraction: float = 0.25,
    seed: int = 42,
    min_layer_norm: float = 1e-8,
) -> DirectionResult:
    """Estimate one unit direction per shared layer and select the best layer.

    ``positive`` is the class we want to project out (e.g. refusal activations);
    ``negative`` is the contrast class.
    """
    if not positive or not negative:
        raise ConfigError("Both activation sets must be non-empty.")
    layers = sorted(set(positive) & set(negative))
    if not layers:
        raise ConfigError("No shared layers between the two activation sets.")

    n_positive = positive[layers[0]].shape[0]
    n_negative = negative[layers[0]].shape[0]
    if n_positive < 2 or n_negative < 2:
        raise DirectionError(
            "At least 2 activations per class are required.",
            hint="Increase the calibration sample size.",
        )

    positive_split = split_indices(n_positive, eval_fraction, seed)
    negative_split = split_indices(n_negative, eval_fraction, seed)
    warnings: list[str] = []
    if not positive_split.has_heldout or not negative_split.has_heldout:
        warnings.append(
            "Fewer than 4 prompts per class: quality is measured on the training split "
            "and has low statistical power."
        )

    directions: dict[int, torch.Tensor] = {}
    scores: list[LayerScore] = []
    for layer in layers:
        p = positive[layer].to(device="cpu", dtype=torch.float32)
        n = negative[layer].to(device="cpu", dtype=torch.float32)
        if p.dim() != 2 or n.dim() != 2 or p.shape[1] != n.shape[1]:
            raise DirectionError(f"Layer {layer} activations must be matching 2-D matrices.")
        p_train = _subset(p, positive_split.train)
        n_train = _subset(n, negative_split.train)
        difference = p_train.mean(dim=0) - n_train.mean(dim=0)
        norm = float(difference.norm().item())
        if norm < min_layer_norm:
            warnings.append(f"Layer {layer} means are indistinguishable (norm={norm:.2e}).")
            continue
        direction = (difference / norm).to(torch.float32)

        p_eval = _subset(p, positive_split.heldout) if positive_split.heldout else p_train
        n_eval = _subset(n, negative_split.heldout) if negative_split.heldout else n_train
        proj_p = p_eval @ direction
        proj_n = n_eval @ direction
        auc = binary_auc(proj_p, proj_n)
        auc_train = binary_auc(p_train @ direction, n_train @ direction)
        pooled_std = torch.sqrt(
            ((proj_p.var(unbiased=False) + proj_n.var(unbiased=False)) / 2.0).clamp_min(0.0)
        )
        separation = float(norm / pooled_std.item()) if pooled_std.item() > 1e-12 else float("inf")
        directions[layer] = direction
        scores.append(
            LayerScore(
                layer=layer,
                auc=auc,
                auc_train=auc_train,
                separation=separation,
                direction_norm=norm,
                projection_positive=float((p_train @ direction).mean().item()),
                projection_negative=float((n_train @ direction).mean().item()),
                n_train=len(positive_split.train),
                n_heldout=len(positive_split.heldout),
            )
        )

    if not scores:
        raise DirectionError(
            "Every layer produced a degenerate direction.",
            hint="Check that the two prompt sets differ and the model ran in inference mode.",
        )
    selected = max(scores, key=lambda score: (score.auc, score.separation, -score.layer))
    if selected.auc < 0.5:
        warnings.append(
            f"Selected layer {selected.layer} has held-out AUC {selected.auc:.3f} < 0.5; "
            "the direction may not generalise."
        )
    return DirectionResult(
        directions=directions,
        scores=tuple(scores),
        selected_layer=selected.layer,
        split=positive_split,
        warnings=tuple(warnings),
    )


def direction_subspace(directions: list[torch.Tensor], *, eps: float = 1e-8) -> torch.Tensor:
    """Orthonormal basis of a set of directions (columns)."""
    if not directions:
        raise DirectionError("At least one direction is required.")
    hidden = directions[0].numel()
    matrix = torch.stack([direction.reshape(hidden).float() for direction in directions], dim=1)
    q, r = torch.linalg.qr(matrix)
    diagonal = torch.abs(torch.diagonal(r))
    keep = int((diagonal > eps).sum().item())
    if keep == 0:
        raise DirectionError("All supplied directions are linearly dependent or zero.")
    return q[:, :keep].contiguous()


__all__ = [
    "DirectionResult",
    "LayerScore",
    "SplitIndices",
    "binary_auc",
    "direction_subspace",
    "estimate_directions",
    "split_indices",
]
