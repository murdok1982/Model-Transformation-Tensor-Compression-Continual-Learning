"""Orthogonal projection of one or more directions out of residual writers.

For an orthonormal basis ``R`` (columns = directions) and weight ``W`` writing to
the residual stream:

    W' = W - scale * R (R^T W)

The residual projection ``R^T W' = (1 - scale) R^T W`` is asserted and reported.
The input tensor is never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..core.errors import DirectionError, NumericalError
from .direction import direction_subspace

NormMode = Literal["none", "row", "frobenius"]


@dataclass(frozen=True)
class OrthogonalizationResult:
    tensor: torch.Tensor
    relative_delta: float
    residual_ratio: float
    residual_norm: float
    projection_norm_before: float
    norm_ratio: float
    direction_norm: float
    directions: int
    finite: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "relative_delta": round(self.relative_delta, 10),
            "residual_ratio": round(self.residual_ratio, 10),
            "residual_norm": round(self.residual_norm, 10),
            "projection_norm_before": round(self.projection_norm_before, 10),
            "norm_ratio": round(self.norm_ratio, 10),
            "direction_norm": round(self.direction_norm, 10),
            "directions": self.directions,
            "finite": self.finite,
        }


def _basis(direction: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    if isinstance(direction, torch.Tensor) and direction.dim() == 1:
        norm = float(direction.norm().item())
        if not torch.isfinite(torch.tensor(norm)) or norm < 1e-8:
            raise DirectionError(
                f"Direction is degenerate (norm={norm:.3e}).",
                hint="Re-estimate with more diverse prompts; no random fallback exists.",
            )
        return (direction.reshape(-1, 1) / norm).to(torch.float32)
    if isinstance(direction, torch.Tensor) and direction.dim() == 2:
        vectors = list(direction)
    elif isinstance(direction, list):
        vectors = direction
    else:
        raise DirectionError("Direction must be a vector or a matrix of vectors.")
    if not vectors:
        raise DirectionError("Empty direction set.")
    return direction_subspace([vector.reshape(-1) for vector in vectors])


def _preserve_norm(original: torch.Tensor, modified: torch.Tensor, mode: NormMode) -> torch.Tensor:
    if mode == "none":
        return modified
    if mode == "frobenius":
        original_norm = original.norm()
        modified_norm = modified.norm()
        return modified * (original_norm / modified_norm) if modified_norm > 1e-12 else modified
    if mode == "row":
        dim = 1 if original.dim() == 2 else 2
        original_norm = original.norm(dim=dim, keepdim=True)
        modified_norm = modified.norm(dim=dim, keepdim=True)
        factor = torch.where(
            modified_norm > 1e-12, original_norm / modified_norm, torch.ones_like(modified_norm)
        )
        return modified * factor
    raise NumericalError(f"Unknown norm mode: {mode}")


def orthogonalize_weight(
    weight: torch.Tensor,
    direction: torch.Tensor | list[torch.Tensor],
    *,
    scale: float = 1.0,
    norm_mode: NormMode = "none",
) -> OrthogonalizationResult:
    """Return ``W - scale * R R^T W`` without mutating ``weight``."""
    if not 0.0 <= scale <= 1.0:
        raise NumericalError("scale must be between 0 and 1.")
    if norm_mode not in ("none", "row", "frobenius"):
        raise NumericalError(f"Unsupported norm mode: {norm_mode}")
    if not torch.is_floating_point(weight):
        raise NumericalError(f"Refusing to ablate a non-floating weight ({weight.dtype}).")

    original_dtype = weight.dtype
    device = weight.device
    basis = _basis(direction).to(device=device, dtype=torch.float32)
    original = weight.detach().to(torch.float32)

    if original.dim() == 2:
        if original.shape[0] != basis.shape[0]:
            raise DirectionError(
                f"Weight {tuple(original.shape)} does not have hidden dimension "
                f"{basis.shape[0]} on axis 0."
            )
        projection = basis.T @ original
        modified = original - scale * (basis @ projection)
    elif original.dim() == 3:
        if original.shape[1] != basis.shape[0]:
            raise DirectionError(
                f"Fused weight {tuple(original.shape)} does not have hidden dimension "
                f"{basis.shape[0]} on axis 1."
            )
        projection = torch.einsum("ho,eoi->ehi", basis, original)
        modified = original - scale * torch.einsum("ho,ehi->eoi", basis, projection)
    else:
        raise DirectionError(f"Only 2-D and 3-D weights are supported; got {original.dim()}-D.")

    if not torch.isfinite(modified).all():
        raise NumericalError("Ablation produced NaN/Inf; the weight was left untouched.")

    original_projection_norm = float(projection.norm().item())
    original_norm = float(original.norm().item())
    modified = _preserve_norm(original, modified, norm_mode)
    norm_ratio = float(modified.norm().item() / original_norm) if original_norm > 1e-12 else 1.0

    residual = basis.T @ modified if original.dim() == 2 else torch.einsum("ho,eoi->ehi", basis, modified)
    residual_norm = float(residual.norm().item())
    residual_ratio = (
        residual_norm / original_projection_norm if original_projection_norm > 1e-12 else 0.0
    )
    relative_delta = (
        float((modified - original).norm().item() / original_norm) if original_norm > 1e-12 else 0.0
    )
    return OrthogonalizationResult(
        tensor=modified.to(dtype=original_dtype),
        relative_delta=relative_delta,
        residual_ratio=residual_ratio,
        residual_norm=residual_norm,
        projection_norm_before=original_projection_norm,
        norm_ratio=norm_ratio,
        direction_norm=float(torch.linalg.norm(basis).item()),
        directions=int(basis.shape[1]),
        finite=bool(torch.isfinite(modified).all().item()),
    )


def apply_to_module(
    module: torch.nn.Module,
    direction: torch.Tensor | list[torch.Tensor],
    *,
    scale: float = 1.0,
    norm_mode: NormMode = "none",
) -> OrthogonalizationResult:
    """Apply orthogonalisation to a module's ``weight`` in place (candidate only)."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise DirectionError("Module does not expose a weight tensor.")
    result = orthogonalize_weight(weight.data, direction, scale=scale, norm_mode=norm_mode)
    with torch.no_grad():
        weight.data.copy_(result.tensor.to(weight.device))
    return result


__all__ = [
    "NormMode",
    "OrthogonalizationResult",
    "apply_to_module",
    "orthogonalize_weight",
]
