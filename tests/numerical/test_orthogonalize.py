from __future__ import annotations

import pytest
import torch

from murdok_model_forge.ablation.direction import direction_subspace
from murdok_model_forge.ablation.orthogonalize import (
    apply_to_module,
    orthogonalize_weight,
)
from murdok_model_forge.core.errors import DirectionError, NumericalError

pytestmark = pytest.mark.numerical


def test_projection_removed() -> None:
    torch.manual_seed(0)
    weight = torch.randn(16, 10)
    original = weight.clone()
    direction = torch.randn(16)
    result = orthogonalize_weight(weight, direction)
    unit = direction / direction.norm()
    assert torch.equal(weight, original)  # input is never mutated
    assert float((unit @ result.tensor).norm()) <= 1e-5 * float((unit @ weight).norm())
    assert result.finite is True
    assert result.directions == 1


def test_subspace_removed() -> None:
    torch.manual_seed(1)
    weight = torch.randn(12, 8)
    directions = [torch.randn(12), torch.randn(12)]
    result = orthogonalize_weight(weight, directions, scale=1.0)
    basis = direction_subspace(directions)
    residual = basis.T @ result.tensor
    assert float(residual.norm()) <= 1e-4
    assert result.directions == 2


def test_fused_weight_supported() -> None:
    torch.manual_seed(2)
    weight = torch.randn(3, 10, 6)
    direction = torch.randn(10)
    result = orthogonalize_weight(weight, direction)
    assert result.tensor.shape == weight.shape
    assert result.finite is True


def test_degenerate_rejected() -> None:
    with pytest.raises(DirectionError):
        orthogonalize_weight(torch.randn(8, 8), torch.zeros(8))
    with pytest.raises(NumericalError):
        orthogonalize_weight(torch.randn(8, 8), torch.randn(8), scale=2.0)


def test_apply_to_module_in_place() -> None:
    import torch.nn as nn

    module = nn.Linear(6, 6, bias=False)
    direction = torch.randn(6)
    before = module.weight.detach().clone()
    result = apply_to_module(module, direction)
    assert not torch.equal(before, module.weight)
    unit = direction / direction.norm()
    assert float((unit @ module.weight.detach()).norm()) < 1e-4
    assert result.relative_delta > 0
