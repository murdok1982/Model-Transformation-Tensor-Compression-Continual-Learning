from __future__ import annotations

import pytest
import torch

from murdok_model_forge.compression.mpo import MPOLinear
from murdok_model_forge.compression.tensorize import choose_shape
from murdok_model_forge.compression.tt_svd import RankSpec
from murdok_model_forge.core.errors import DtypeError

pytestmark = pytest.mark.numerical


def test_forward_equivalence_and_gradients() -> None:
    torch.manual_seed(4)
    weight = torch.randn(32, 24, dtype=torch.float64)
    shape = choose_shape(32, 24, 4)
    layer, result = MPOLinear.from_weight(
        weight, shape, RankSpec(policy="fixed", max_rank=64)
    )
    layer = layer.double()
    x = torch.randn(5, 24, dtype=torch.float64)
    observed = layer(x)
    expected = x @ weight.T
    torch.testing.assert_close(observed, expected, rtol=1e-8, atol=1e-8)
    loss = layer(x).sum()
    loss.backward()
    assert layer.cores[0].grad is not None
    assert torch.isfinite(layer.cores[0].grad).all()
    dense = layer.reconstruct_weight()
    assert dense.shape == weight.shape


def test_dtype_mismatch_fails_closed() -> None:
    weight = torch.randn(16, 16)
    layer, _ = MPOLinear.from_weight(weight, choose_shape(16, 16, 2))
    with pytest.raises(DtypeError):
        layer(torch.randn(2, 16, dtype=torch.float64))


def test_stats_separate_params_from_dense() -> None:
    weight = torch.randn(64, 64)
    layer, _ = MPOLinear.from_weight(
        weight, choose_shape(64, 64, 4), RankSpec(policy="fixed", max_rank=2)
    )
    stats = layer.compression_stats()
    assert stats["dense_params"] == 4096
    assert stats["params"] < stats["dense_params"]
    assert stats["order"] == 4
