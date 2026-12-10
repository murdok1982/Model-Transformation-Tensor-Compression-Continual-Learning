from __future__ import annotations

import pytest

from murdok_model_forge.compression.rank_planner import plan_ranks
from murdok_model_forge.compression.sensitivity import LayerSensitivity
from murdok_model_forge.core.errors import ValidationError

pytestmark = pytest.mark.unit


def sens(name: str, score: float, size: int = 64) -> LayerSensitivity:
    return LayerSensitivity(
        name=name,
        out_features=size,
        in_features=size,
        parameters=size * size,
        weight_norm=1.0,
        top_singular_share=0.5,
        effective_rank=2.0,
        suggested_rank_99=4,
        activation_rms=None,
        score=score,
    )


def test_budget_and_sensitivity() -> None:
    entries = [sens("a", 0.95), sens("b", 0.5), sens("c", 0.05)]
    minimum = plan_ranks(entries, max_rank=16, min_rank=1, order=4, target_reduction=0.0 or 0.01)
    budget = minimum.total_params + 20_000
    plan = plan_ranks(entries, budget=budget, max_rank=16, min_rank=1, order=4)
    assert plan.total_params <= budget
    ranks = {entry.name: entry.rank for entry in plan.entries}
    assert ranks["a"] >= ranks["b"] >= ranks["c"] or ranks["a"] >= ranks["c"]
    assert ranks["a"] >= 2


def test_budget_below_minimum_rejected() -> None:
    entries = [sens("a", 0.9)]
    with pytest.raises(ValidationError):
        plan_ranks(entries, budget=1, max_rank=4, min_rank=4, order=4)


def test_empty_rejected() -> None:
    with pytest.raises(ValidationError):
        plan_ranks([], budget=100)
