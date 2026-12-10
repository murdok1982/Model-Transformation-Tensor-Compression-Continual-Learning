from __future__ import annotations

import pytest
import torch

from murdok_model_forge.continual.ogd import project_delta, project_deltas, subspace_residual

pytestmark = pytest.mark.numerical


def test_projection_orthogonality() -> None:
    torch.manual_seed(0)
    delta = torch.randn(8, 6)
    raw = torch.randn(6, 3)
    basis, _ = torch.linalg.qr(raw)
    projected = project_delta(delta, basis)
    residual = delta.new_tensor(subspace_residual(projected, basis))
    assert float(residual) <= 1e-5
    assert float((projected - delta).norm()) > 0


def test_removed_ratio_and_missing_basis() -> None:
    torch.manual_seed(1)
    deltas = {"a": torch.randn(4, 4), "b": torch.randn(4, 4)}
    basis, _ = torch.linalg.qr(torch.randn(4, 2))
    projected, removed = project_deltas(deltas, {"a": basis})
    assert "a" in projected and "b" in projected
    assert removed["a"] > 0.0
    assert removed["b"] == 0.0
    assert torch.equal(projected["b"], deltas["b"])
