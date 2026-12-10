"""Budgeted rank allocation driven by sensitivity.

The planner never applies a uniform rank by default. It starts every layer at
``min_rank`` and greedily spends the remaining parameter budget on the layer
with the highest sensitivity per added parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.errors import ValidationError
from .sensitivity import LayerSensitivity
from .tensorize import choose_shape


@dataclass(frozen=True)
class LayerPlan:
    name: str
    out_features: int
    in_features: int
    order: int
    sensitivity: float
    rank: int
    params: int
    dense_params: int

    @property
    def reduction(self) -> float:
        return 1.0 - self.params / self.dense_params if self.dense_params else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "out_features": self.out_features,
            "in_features": self.in_features,
            "order": self.order,
            "sensitivity": self.sensitivity,
            "rank": self.rank,
            "params": self.params,
            "dense_params": self.dense_params,
            "reduction": self.reduction,
        }


@dataclass(frozen=True)
class RankPlan:
    entries: tuple[LayerPlan, ...]
    budget: int
    total_params: int
    dense_params: int

    @property
    def reduction(self) -> float:
        return 1.0 - self.total_params / self.dense_params if self.dense_params else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "budget": self.budget,
            "total_params": self.total_params,
            "dense_params": self.dense_params,
            "reduction": self.reduction,
            "layers": [entry.to_dict() for entry in self.entries],
        }


def _params_for(out_features: int, in_features: int, order: int, rank: int) -> int:
    shape = choose_shape(out_features, in_features, order)
    ranks = (1, *([rank] * (order - 1)), 1)
    return shape.params_for(ranks)


def plan_ranks(
    sensitivities: list[LayerSensitivity],
    *,
    budget: int | None = None,
    max_rank: int = 32,
    min_rank: int = 1,
    order: int = 4,
    target_reduction: float | None = None,
) -> RankPlan:
    if not sensitivities:
        raise ValidationError("At least one layer is required to build a rank plan.")
    if max_rank < min_rank:
        raise ValidationError("max_rank must be >= min_rank.")
    if target_reduction is not None and not 0.0 <= target_reduction < 1.0:
        raise ValidationError("target_reduction must be in [0, 1).")

    dense_total = sum(entry.parameters for entry in sensitivities)
    if budget is None:
        if target_reduction is None:
            target_reduction = 0.5
        budget = max(1, int(dense_total * (1.0 - target_reduction)))
    if budget >= dense_total:
        # No compression requested; cap at dense-compatible ranks.
        budget = int(dense_total * 0.99)

    ranks: dict[str, int] = {}
    params: dict[str, int] = {}
    for entry in sensitivities:
        rank = min(min_rank, max_rank)
        ranks[entry.name] = rank
        params[entry.name] = _params_for(entry.out_features, entry.in_features, order, rank)

    total = sum(params.values())
    if total > budget:
        raise ValidationError(
            "The budget is smaller than the minimum representation.",
            context={"minimum_params": total, "budget": budget},
        )

    ordered = sorted(sensitivities, key=lambda item: (-item.score, item.name))
    while True:
        best: tuple[float, str] | None = None
        for entry in ordered:
            current = ranks[entry.name]
            if current >= max_rank:
                continue
            next_params = _params_for(entry.out_features, entry.in_features, order, current + 1)
            delta = next_params - params[entry.name]
            if delta <= 0 or total + delta > budget:
                continue
            # Marginal benefit per parameter: sensitivity weighted by the
            # relative error reduction of increasing the bond rank.
            benefit = entry.score * (1.0 / (current + 1) - 1.0 / (current + 2)) / delta
            if best is None or benefit > best[0]:
                best = (benefit, entry.name)
        if best is None:
            break
        name = best[1]
        entry = next(item for item in ordered if item.name == name)
        ranks[name] += 1
        new_params = _params_for(entry.out_features, entry.in_features, order, ranks[name])
        total += new_params - params[name]
        params[name] = new_params

    entries = tuple(
        LayerPlan(
            name=entry.name,
            out_features=entry.out_features,
            in_features=entry.in_features,
            order=order,
            sensitivity=entry.score,
            rank=ranks[entry.name],
            params=params[entry.name],
            dense_params=entry.parameters,
        )
        for entry in sorted(sensitivities, key=lambda item: item.name)
    )
    return RankPlan(
        entries=entries,
        budget=budget,
        total_params=total,
        dense_params=dense_total,
    )


def plan_from_budget(
    sensitivities: list[LayerSensitivity],
    *,
    model_param_budget: int,
    non_linear_params: int,
    **kwargs: object,
) -> RankPlan:
    linear_budget = max(1, int(model_param_budget) - int(non_linear_params))
    return plan_ranks(sensitivities, budget=linear_budget, **kwargs)  # type: ignore[arg-type]


__all__ = ["LayerPlan", "RankPlan", "plan_from_budget", "plan_ranks"]
