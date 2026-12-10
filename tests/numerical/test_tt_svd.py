from __future__ import annotations

import math

import pytest
import torch

from murdok_model_forge.compression.tensorize import choose_shape
from murdok_model_forge.compression.tt_svd import RankSpec, reconstruct_from_cores, tt_svd
from murdok_model_forge.core.errors import NumericalError, ShapeError

pytestmark = pytest.mark.numerical


def test_roundtrip_error() -> None:
    torch.manual_seed(0)
    weight = torch.randn(64, 64, dtype=torch.float64)
    shape = choose_shape(64, 64, 4)
    result = tt_svd(
        weight, shape, RankSpec(policy="fixed", max_rank=64), work_dtype=torch.float64
    )
    restored = reconstruct_from_cores(result.cores, shape)
    relative = (restored - weight).norm() / weight.norm()
    assert relative < 1e-10
    assert result.relative_error < 1e-10


def test_error_identity() -> None:
    torch.manual_seed(1)
    weight = torch.randn(64, 64, dtype=torch.float64)
    shape = choose_shape(64, 64, 4)
    result = tt_svd(
        weight, shape, RankSpec(policy="energy", energy=0.9, max_rank=3), work_dtype=torch.float64
    )
    assert result.ranks[0] == 1 and result.ranks[-1] == 1
    identity = sum(error**2 for error in result.per_step_error)
    observed = (result.relative_error * float(weight.norm().item())) ** 2
    assert math.isclose(identity, observed, rel_tol=1e-8, abs_tol=1e-8)


def test_energy_policy() -> None:
    torch.manual_seed(2)
    weight = torch.randn(64, 64, dtype=torch.float64)
    shape = choose_shape(64, 64, 4)
    result = tt_svd(
        weight, shape, RankSpec(policy="energy", energy=0.9, max_rank=32), work_dtype=torch.float64
    )
    assert all(rank <= 32 for rank in result.ranks)
    assert min(result.per_step_energy) >= 0.9 - 1e-12


def test_budget_policy() -> None:
    torch.manual_seed(3)
    weight = torch.randn(64, 64)
    shape = choose_shape(64, 64, 4)
    budget = 2000
    result = tt_svd(weight, shape, RankSpec(policy="budget", budget_params=budget, max_rank=32))
    assert result.params <= budget


def test_invalid_inputs() -> None:
    with pytest.raises(NumericalError):
        RankSpec(max_rank=0)
    with pytest.raises(NumericalError):
        RankSpec(energy=0.0)
    with pytest.raises(ShapeError):
        tt_svd(torch.randn(10), choose_shape(10, 10, 2))
    bad = torch.randn(16, 16)
    bad[0, 0] = float("nan")
    with pytest.raises(NumericalError):
        tt_svd(bad, choose_shape(16, 16, 2))
