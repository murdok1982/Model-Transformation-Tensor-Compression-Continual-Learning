from __future__ import annotations

import pytest
import torch

from murdok_model_forge.ablation.direction import estimate_directions, split_indices
from murdok_model_forge.core.errors import DirectionError

pytestmark = pytest.mark.numerical


def _activations(seed: int, count: int, hidden: int, shift: float, layers=(0, 1, 2)):
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(count, hidden, generator=generator)
    result = {}
    for layer in layers:
        direction = torch.zeros(hidden)
        direction[layer] = 1.0
        result[layer] = base + shift * direction
    return result


def test_separable_directions() -> None:
    positive = _activations(1, 16, 12, shift=3.0)
    negative = _activations(2, 16, 12, shift=0.0)
    result = estimate_directions(positive, negative, eval_fraction=0.25, seed=7)
    assert result.selected_layer in (0, 1, 2)
    assert all(score.auc >= 0.95 for score in result.scores)
    for layer, direction in result.directions.items():
        assert direction.dim() == 1
        assert direction.norm() == pytest.approx(1.0, abs=1e-5)


def test_degenerate_direction_rejected() -> None:
    same = torch.randn(4, 8)
    with pytest.raises(DirectionError):
        estimate_directions({0: same}, {0: same.clone()})


def test_split_determinism() -> None:
    first = split_indices(10, 0.25, 42)
    second = split_indices(10, 0.25, 42)
    assert first == second
    assert len(first.train) + len(first.heldout) == 10
    assert not split_indices(3, 0.25, 42).heldout
