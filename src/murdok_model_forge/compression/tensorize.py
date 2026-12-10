"""Normative tensorisation of a weight matrix into an MPO tensor.

Index convention: ``(out, in) -> (m1, n1, ..., md, nd)`` with the interleaved
permutation. Padding is zero-fill; the logical shape is always recoverable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ..core.errors import ShapeError, ValidationError


@dataclass(frozen=True)
class TensorShape:
    order: int
    out_factors: tuple[int, ...]
    in_factors: tuple[int, ...]
    logical_out: int
    logical_in: int

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ShapeError("MPO order must be >= 1.")
        if self.order != len(self.out_factors) or self.order != len(self.in_factors):
            raise ShapeError("Factor count does not match the MPO order.")
        if any(factor < 1 for factor in (*self.out_factors, *self.in_factors)):
            raise ShapeError("Every tensor factor must be >= 1.")
        if self.padded_out < self.logical_out or self.padded_in < self.logical_in:
            raise ShapeError("Padded dimensions are smaller than the logical dimensions.")

    @property
    def padded_out(self) -> int:
        return math.prod(self.out_factors)

    @property
    def padded_in(self) -> int:
        return math.prod(self.in_factors)

    @property
    def site_dims(self) -> tuple[int, ...]:
        return tuple(m * n for m, n in zip(self.out_factors, self.in_factors, strict=True))

    @property
    def exact(self) -> bool:
        return self.padded_out == self.logical_out and self.padded_in == self.logical_in

    @property
    def padding_overhead(self) -> float:
        base = self.logical_out * self.logical_in
        if base == 0:
            return 0.0
        return (self.padded_out * self.padded_in) / base - 1.0

    def core_shapes(self, ranks: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
        if len(ranks) != self.order + 1:
            raise ShapeError("Expected order+1 bond ranks.")
        if ranks[0] != 1 or ranks[-1] != 1:
            raise ShapeError("Boundary bond ranks must be 1.")
        return [
            (ranks[k], self.out_factors[k], self.in_factors[k], ranks[k + 1])
            for k in range(self.order)
        ]

    def params_for(self, ranks: tuple[int, ...]) -> int:
        return sum(r0 * m * n * r1 for r0, m, n, r1 in self.core_shapes(ranks))

    def to_dict(self) -> dict[str, object]:
        return {
            "order": self.order,
            "out_factors": list(self.out_factors),
            "in_factors": list(self.in_factors),
            "logical_out": self.logical_out,
            "logical_in": self.logical_in,
            "padded_out": self.padded_out,
            "padded_in": self.padded_in,
            "exact": self.exact,
            "padding_overhead": self.padding_overhead,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TensorShape:
        return cls(
            order=int(payload["order"]),
            out_factors=tuple(int(v) for v in payload["out_factors"]),
            in_factors=tuple(int(v) for v in payload["in_factors"]),
            logical_out=int(payload["logical_out"]),
            logical_in=int(payload["logical_in"]),
        )


def balanced_factors(dimension: int, order: int) -> tuple[int, ...]:
    """Factor ``dimension`` into ``order`` factors with minimal padding.

    Candidates are enumerated up to a small padding budget; ties are broken by
    balance (smallest max/min ratio). This avoids the pathological padding that
    a naive ``round(n ** (1/order))`` produces for numbers like 48.
    """
    if dimension < 1 or order < 1:
        raise ValidationError("Dimension and order must be positive.")
    if order == 1:
        return (dimension,)

    def rec(remaining: int, slots: int) -> list[tuple[int, ...]]:
        if slots == 1:
            return [(remaining,)]
        results: list[tuple[int, ...]] = []
        for factor in range(1, int(remaining**0.5) + 1):
            if remaining % factor == 0:
                other = remaining // factor
                results.extend((factor, *tail) for tail in rec(other, slots - 1))
                if factor != other:
                    results.extend((other, *tail) for tail in rec(factor, slots - 1))
        return results

    budget = max(dimension + 1, int(dimension * 1.30) + 1)
    best: tuple[float, float, tuple[int, ...]] | None = None
    for padded in range(dimension, budget):
        for factors in rec(padded, order):
            padding = (padded - dimension) / dimension
            imbalance = max(factors) / max(min(factors), 1)
            key = (padding, imbalance)
            if best is None or key < best[:2]:
                best = (padding, imbalance, factors)
    if best is None:
        target = max(1, round(dimension ** (1.0 / order)))
        fallback = [target] * order
        while math.prod(fallback) < dimension:
            index = min(range(order), key=lambda i: fallback[i])
            fallback[index] += 1
        return tuple(fallback)
    return best[2]


def choose_shape(out_features: int, in_features: int, order: int = 4) -> TensorShape:
    if out_features < 1 or in_features < 1:
        raise ShapeError("Linear dimensions must be positive.")
    return TensorShape(
        order=order,
        out_factors=balanced_factors(out_features, order),
        in_factors=balanced_factors(in_features, order),
        logical_out=out_features,
        logical_in=in_features,
    )


def from_factors(
    out_factors: tuple[int, ...],
    in_factors: tuple[int, ...],
    logical_out: int,
    logical_in: int,
) -> TensorShape:
    """Build and validate a shape from explicit factors."""
    return TensorShape(
        order=len(out_factors),
        out_factors=tuple(out_factors),
        in_factors=tuple(in_factors),
        logical_out=logical_out,
        logical_in=logical_in,
    )


def pad_matrix(weight: torch.Tensor, padded_out: int, padded_in: int) -> torch.Tensor:
    rows, cols = weight.shape
    if rows == padded_out and cols == padded_in:
        return weight
    if rows > padded_out or cols > padded_in:
        raise ShapeError("Cannot pad a matrix down to a smaller shape.")
    return torch.nn.functional.pad(weight, (0, padded_in - cols, 0, padded_out - rows))


def tensorize(weight: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    if weight.dim() != 2 or tuple(weight.shape) != (shape.logical_out, shape.logical_in):
        raise ShapeError(
            f"Weight {tuple(weight.shape)} does not match logical "
            f"{(shape.logical_out, shape.logical_in)}."
        )
    padded = pad_matrix(weight, shape.padded_out, shape.padded_in)
    split = padded.reshape(*shape.out_factors, *shape.in_factors)
    permutation: list[int] = []
    for k in range(shape.order):
        permutation.extend([k, shape.order + k])
    return split.permute(permutation).contiguous()


def untensorize(tensor: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    permutation: list[int] = []
    for k in range(shape.order):
        permutation.extend([k, shape.order + k])
    inverse = [permutation.index(i) for i in range(2 * shape.order)]
    split = tensor.permute(inverse)
    return split.reshape(shape.padded_out, shape.padded_in)


def crop(matrix: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    if matrix.shape[0] == shape.logical_out and matrix.shape[1] == shape.logical_in:
        return matrix
    return matrix[: shape.logical_out, : shape.logical_in].contiguous()


def pad_input(x: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    width = x.shape[-1]
    if width == shape.padded_in:
        return x
    if width != shape.logical_in:
        raise ShapeError(
            f"Input has {width} features; expected {shape.logical_in} or {shape.padded_in}."
        )
    return torch.cat([x, x.new_zeros(*x.shape[:-1], shape.padded_in - width)], dim=-1)


def factorizations(dimension: int, order: int, *, max_overhead: float = 0.35) -> list[tuple[int, ...]]:
    """Enumerate factorisations of ``dimension`` with bounded padding."""

    def rec(remaining: int, slots: int) -> list[tuple[int, ...]]:
        if slots == 1:
            return [(remaining,)]
        results: list[tuple[int, ...]] = []
        for factor in range(1, int(remaining**0.5) + 1):
            if remaining % factor == 0:
                other = remaining // factor
                results.extend((factor, *tail) for tail in rec(other, slots - 1))
                if factor != other:
                    results.extend((other, *tail) for tail in rec(factor, slots - 1))
        return results

    candidates: set[tuple[int, ...]] = set()
    if dimension > 0:
        for padded in range(dimension, max(dimension + 1, int(dimension * (1 + max_overhead)) + 1)):
            for factors in rec(padded, order):
                if math.prod(factors) == padded:
                    candidates.add(factors)
    if not candidates:
        candidates.add(balanced_factors(dimension, order))
    return sorted(candidates)


__all__ = [
    "TensorShape",
    "balanced_factors",
    "choose_shape",
    "crop",
    "factorizations",
    "pad_input",
    "pad_matrix",
    "tensorize",
    "untensorize",
]
