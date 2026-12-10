from __future__ import annotations

import pytest
import torch

from murdok_model_forge.compression.shape_search import best_shape, search_shapes
from murdok_model_forge.compression.tensorize import (
    choose_shape,
    crop,
    from_factors,
    tensorize,
    untensorize,
)
from murdok_model_forge.core.errors import ShapeError

pytestmark = pytest.mark.numerical


def test_padding_roundtrip() -> None:
    torch.manual_seed(0)
    weight = torch.randn(50, 30)
    shape = from_factors((3, 3, 3, 3), (3, 3, 3, 3), 50, 30)
    assert not shape.exact
    restored = crop(untensorize(tensorize(weight, shape), shape), shape)
    assert torch.equal(restored, weight)


def test_exact_factorization_roundtrip() -> None:
    shape = from_factors((2, 2, 4, 4), (2, 2, 4, 4), 64, 64)
    assert shape.exact
    weight = torch.randn(64, 64)
    restored = crop(untensorize(tensorize(weight, shape), shape), shape)
    assert torch.equal(restored, weight)


def test_shape_validation() -> None:
    with pytest.raises(ShapeError):
        from_factors((2, 2), (2,), 4, 4)
    shape = choose_shape(10, 10, 2)
    with pytest.raises(ShapeError):
        tensorize(torch.randn(9, 10), shape)


def test_shape_search() -> None:
    candidates = search_shapes(64, 64, orders=(2, 3, 4), max_rank=16)
    assert candidates
    assert candidates[0].padding_overhead <= 0.5
    chosen = best_shape(64, 64, order=4)
    assert chosen.shape.order == 4
    assert chosen.shape.exact
