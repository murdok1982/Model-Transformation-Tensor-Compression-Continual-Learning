"""Sequential TT-SVD / MPO decomposition with explicit error accounting.

For a tensor ``W`` and truncation errors ``eps_k`` the construction guarantees

    ||W - W_hat||_F^2 = sum_k eps_k^2

which is asserted by the numerical test suite.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import torch

from ..core.errors import NumericalError, ShapeError
from .tensorize import TensorShape, crop, tensorize, untensorize

RankPolicy = Literal["fixed", "energy", "tolerance", "budget"]
Canonical = Literal["left", "right"]


@dataclass(frozen=True)
class RankSpec:
    policy: RankPolicy = "energy"
    max_rank: int = 64
    energy: float = 0.99
    tolerance: float = 1e-3
    budget_params: int | None = None

    def __post_init__(self) -> None:
        if self.policy not in ("fixed", "energy", "tolerance", "budget"):
            raise NumericalError(f"Unknown rank policy: {self.policy}")
        if self.max_rank < 1:
            raise NumericalError("max_rank must be >= 1.")
        if not 0.0 < self.energy <= 1.0:
            raise NumericalError("energy must be in (0, 1].")
        if self.tolerance <= 0.0:
            raise NumericalError("tolerance must be > 0.")


@dataclass
class DecompositionResult:
    method: str
    shape: TensorShape
    ranks: tuple[int, ...]
    relative_error: float
    per_step_error: list[float]
    per_step_energy: list[float]
    params: int
    dense_params: int
    elapsed_s: float
    cores: list[torch.Tensor] = field(repr=False)
    precision: str = "float32"
    padding_overhead: float = 0.0

    @property
    def compression_ratio(self) -> float:
        return self.dense_params / self.params if self.params else 0.0

    @property
    def parameter_reduction(self) -> float:
        return 1.0 - self.params / self.dense_params if self.dense_params else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "shape": self.shape.to_dict(),
            "ranks": list(self.ranks),
            "relative_error": self.relative_error,
            "per_step_error": self.per_step_error,
            "per_step_energy": self.per_step_energy,
            "params": self.params,
            "dense_params": self.dense_params,
            "compression_ratio": self.compression_ratio,
            "parameter_reduction": self.parameter_reduction,
            "elapsed_s": self.elapsed_s,
            "padding_overhead": self.padding_overhead,
            "precision": self.precision,
        }


def _validate_weight(weight: torch.Tensor) -> None:
    if weight.dim() != 2:
        raise ShapeError("Only 2-D linear weights can be tensorised.")
    if not torch.is_floating_point(weight):
        raise NumericalError("Weights must be floating point.")
    if not torch.isfinite(weight).all():
        raise NumericalError("Weights contain NaN or Inf.")


def _bond_rank(
    singular_values: torch.Tensor,
    spec: RankSpec,
    *,
    max_possible: int,
    step_tolerance: float,
) -> tuple[int, float, float]:
    values = singular_values.to(torch.float64)
    total = float((values**2).sum())
    if total <= 0.0:
        return 1, 0.0, 1.0
    cap = max(1, min(spec.max_rank, max_possible, int(values.numel())))

    if spec.policy == "fixed":
        rank = cap
    elif spec.policy == "energy":
        cumulative = torch.cumsum(values**2, dim=0) / total
        index = int(torch.searchsorted(cumulative, torch.tensor(spec.energy, dtype=cumulative.dtype)))
        rank = min(index + 1, cap)
    elif spec.policy == "tolerance":
        tail = total - torch.cumsum(values**2, dim=0)
        hits = torch.nonzero(tail <= step_tolerance**2, as_tuple=False)
        rank = int(hits[0].item()) + 1 if hits.numel() else cap
        rank = min(rank, cap)
    else:  # budget: uniform rank resolved by the caller
        rank = cap
    rank = max(1, rank)
    kept = float((values[:rank] ** 2).sum())
    return rank, math.sqrt(max(total - kept, 0.0)), kept / total


def _budget_rank(shape: TensorShape, budget: int, max_rank: int) -> int:
    sites = shape.site_dims
    middle = sum(sites[1:-1]) if len(sites) > 2 else 0
    ends = sites[0] + sites[-1]

    def params(rank: int) -> int:
        return int(rank * ends + rank * rank * middle)

    if params(1) > budget:
        return 1
    low, high = 1, max_rank
    while low < high:
        mid = (low + high + 1) // 2
        if params(mid) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def tt_svd(
    weight: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec | None = None,
    *,
    canonical: Canonical = "left",
    work_dtype: torch.dtype | None = None,
) -> DecompositionResult:
    spec = spec or RankSpec()
    _validate_weight(weight)
    if tuple(weight.shape) != (shape.logical_out, shape.logical_in):
        raise ShapeError("Weight shape does not match the tensorisation logical shape.")

    original_dtype = weight.dtype
    work = weight if work_dtype is None else weight.to(work_dtype)
    started = time.perf_counter()
    interleaved = tensorize(work, shape)
    order = shape.order

    if order == 1:
        cores = [interleaved.reshape(1, shape.out_factors[0], shape.in_factors[0], 1).contiguous()]
        errors: list[float] = []
        energies: list[float] = []
    elif canonical == "right":
        cores, errors, energies = _sweep_right(interleaved, shape, spec)
    else:
        cores, errors, energies = _sweep_left(interleaved, shape, spec)

    elapsed = time.perf_counter() - started
    reconstruction = reconstruct_from_cores(cores, shape)
    logical = crop(work, shape)
    difference = crop(reconstruction, shape) - logical
    denominator = float(logical.norm().item())
    relative = float(difference.norm().item()) / denominator if denominator > 0 else 0.0
    ranks = (*(int(core.shape[0]) for core in cores), 1)
    params = sum(int(core.numel()) for core in cores)
    return DecompositionResult(
        method="tt_svd",
        shape=shape,
        ranks=ranks,
        relative_error=relative,
        per_step_error=errors,
        per_step_energy=energies,
        params=params,
        dense_params=shape.logical_out * shape.logical_in,
        elapsed_s=elapsed,
        cores=[core.to(original_dtype).contiguous() for core in cores],
        precision=str(original_dtype).replace("torch.", ""),
        padding_overhead=shape.padding_overhead,
    )


def _sweep_left(
    interleaved: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec,
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    order = shape.order
    sites = shape.site_dims
    cores: list[torch.Tensor] = []
    errors: list[float] = []
    energies: list[float] = []

    budget_rank = (
        _budget_rank(shape, spec.budget_params, spec.max_rank)
        if spec.policy == "budget" and spec.budget_params
        else None
    )
    flat = interleaved.reshape(*sites)
    norm = float(flat.norm().item())
    step_tolerance = spec.tolerance * norm / math.sqrt(max(order - 1, 1)) if norm > 0 else spec.tolerance

    residual = flat.unsqueeze(0)
    del flat, interleaved
    for k in range(order - 1):
        previous_rank = residual.shape[0]
        matrix = residual.reshape(previous_rank * sites[k], -1)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        effective = spec
        if budget_rank is not None:
            effective = RankSpec(policy="fixed", max_rank=budget_rank)
        rank, error, energy = _bond_rank(
            s,
            effective,
            max_possible=min(matrix.shape),
            step_tolerance=step_tolerance,
        )
        core = u[:, :rank].reshape(
            previous_rank, shape.out_factors[k], shape.in_factors[k], rank
        )
        residual = (s[:rank].view(-1, 1) * vh[:rank]).reshape(rank, *sites[k + 1 :])
        cores.append(core.contiguous())
        errors.append(error)
        energies.append(energy)

    final = residual.reshape(
        residual.shape[0], shape.out_factors[-1], shape.in_factors[-1], 1
    )
    cores.append(final.contiguous())
    return cores, errors, energies


def _sweep_right(
    interleaved: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec,
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    order = shape.order
    sites = shape.site_dims
    cores_reversed: list[torch.Tensor] = []
    errors_reversed: list[float] = []
    energies_reversed: list[float] = []

    flat = interleaved.reshape(*sites)
    norm = float(flat.norm().item())
    step_tolerance = spec.tolerance * norm / math.sqrt(max(order - 1, 1)) if norm > 0 else spec.tolerance
    residual = flat.unsqueeze(-1)
    del flat, interleaved
    for k in range(order - 1, 0, -1):
        next_rank = residual.shape[-1]
        matrix = residual.reshape(-1, sites[k] * next_rank)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        rank, error, energy = _bond_rank(
            s,
            spec,
            max_possible=min(matrix.shape),
            step_tolerance=step_tolerance,
        )
        core = vh[:rank].reshape(rank, shape.out_factors[k], shape.in_factors[k], next_rank)
        residual = (u[:, :rank] * s[:rank]).reshape(*sites[:k], rank)
        cores_reversed.append(core.contiguous())
        errors_reversed.append(error)
        energies_reversed.append(energy)
    first = residual.reshape(1, shape.out_factors[0], shape.in_factors[0], residual.shape[-1])
    cores = [first.contiguous(), *reversed(cores_reversed)]
    return cores, list(reversed(errors_reversed)), list(reversed(energies_reversed))


def reconstruct_from_cores(cores: list[torch.Tensor], shape: TensorShape) -> torch.Tensor:
    if len(cores) != shape.order:
        raise ShapeError(f"Expected {shape.order} cores, got {len(cores)}.")
    accumulator = cores[0]
    if accumulator.shape[0] != 1:
        raise ShapeError("First core must have leading bond rank 1.")
    for core in cores[1:]:
        accumulator = torch.tensordot(accumulator, core, dims=([-1], [0]))
    if accumulator.shape[-1] != 1:
        raise ShapeError("Last core must have trailing bond rank 1.")
    squashed = accumulator.squeeze(-1).squeeze(0)
    return untensorize(squashed, shape)


def estimate_peak_bytes(shape: TensorShape, ranks: tuple[int, ...], element_size: int) -> int:
    peak = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.site_dims[k]
        peak = max(peak, prefix * ranks[k + 1] * element_size)
    return int(peak)


__all__ = [
    "Canonical",
    "DecompositionResult",
    "RankPolicy",
    "RankSpec",
    "estimate_peak_bytes",
    "reconstruct_from_cores",
    "tt_svd",
]
