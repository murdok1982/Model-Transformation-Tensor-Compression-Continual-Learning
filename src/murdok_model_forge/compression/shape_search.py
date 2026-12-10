"""Auditable tensorisation search.

Candidates are scored on padding, estimated parameter count at a reference rank
and representational capacity. The search is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tensorize import TensorShape, factorizations


@dataclass(frozen=True)
class ShapeCandidate:
    shape: TensorShape
    padding_overhead: float
    capacity: int
    est_params: int
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            **self.shape.to_dict(),
            "capacity": self.capacity,
            "est_params": self.est_params,
            "score": self.score,
        }


def _capacity(shape: TensorShape) -> int:
    sites = shape.site_dims
    total = 1
    ranks = [1]
    for site in sites[:-1]:
        total *= site
        ranks.append(max(1, total))
    return max(ranks) if len(ranks) > 1 else 1


def _est_params(shape: TensorShape, reference_rank: int) -> int:
    reference_rank = max(1, min(reference_rank, _capacity(shape)))
    ranks = [1] + [reference_rank] * (shape.order - 1) + [1]
    return shape.params_for(tuple(ranks))


def search_shapes(
    out_features: int,
    in_features: int,
    *,
    orders: tuple[int, ...] = (2, 3, 4),
    max_rank: int = 64,
    top_k: int = 5,
) -> list[ShapeCandidate]:
    candidates: list[ShapeCandidate] = []
    for order in orders:
        if order < 2 or order > 6:
            continue
        out_options = factorizations(out_features, order)
        in_options = factorizations(in_features, order)
        for out_factors in out_options[:24]:
            for in_factors in in_options[:24]:
                shape = TensorShape(
                    order=order,
                    out_factors=out_factors,
                    in_factors=in_factors,
                    logical_out=out_features,
                    logical_in=in_features,
                )
                capacity = min(_capacity(shape), max_rank)
                params = _est_params(shape, capacity)
                dense = out_features * in_features
                score = (
                    2.0 * shape.padding_overhead
                    + params / dense
                    + 1.0 / max(capacity, 1)
                )
                candidates.append(
                    ShapeCandidate(
                        shape=shape,
                        padding_overhead=shape.padding_overhead,
                        capacity=capacity,
                        est_params=params,
                        score=score,
                    )
                )
    candidates.sort(key=lambda item: (item.score, item.shape.order))
    return candidates[:top_k]


def best_shape(
    out_features: int,
    in_features: int,
    *,
    order: int | None = None,
    max_rank: int = 64,
) -> ShapeCandidate:
    candidates = search_shapes(
        out_features,
        in_features,
        orders=(order,) if order else (2, 3, 4),
        max_rank=max_rank,
        top_k=1,
    )
    if not candidates:
        raise ValueError("No feasible tensorisation found.")
    return candidates[0]


__all__ = ["ShapeCandidate", "best_shape", "search_shapes"]
