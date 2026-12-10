from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from murdok_model_forge.core.errors import QuantizedModelError
from murdok_model_forge.models.adapters import discover_projections, tied_parameter_names
from murdok_model_forge.models.inspection import count_parameters
from murdok_model_forge.models.loader import load_model, require_transformable

pytestmark = pytest.mark.unit


def test_discover_projections(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    blueprint = discover_projections(loaded.model)
    assert blueprint.num_layers == 2
    assert blueprint.hidden_size == 32
    assert blueprint.counts_by_kind()["attn_out"] == 2
    assert blueprint.counts_by_kind()["mlp_out"] == 2
    assert all(spec.shape[0] == 32 for spec in blueprint.projections)
    assert blueprint.select_layers(0.0, 1.0) == (0, 1)


def test_quantized_rejected(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    loaded.quantized = True
    with pytest.raises(QuantizedModelError):
        require_transformable(loaded)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(16, 16, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(32, 16, bias=False)
        self.block_sparse_moe = nn.Module()
        self.block_sparse_moe.experts = nn.ModuleList(
            [
                nn.ModuleDict({"down_proj": nn.Linear(32, 16, bias=False)}),
                nn.ModuleDict({"down_proj": nn.Linear(32, 16, bias=False)}),
            ]
        )


def test_moe_discovery() -> None:
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_Block()])
    model.config = type(
        "Config",
        (),
        {"hidden_size": 16, "num_hidden_layers": 1, "architectures": ["FakeMoE"]},
    )()
    blueprint = discover_projections(model)
    moe = [spec for spec in blueprint.projections if spec.kind == "moe_out"]
    assert moe and moe[0].fused is True
    assert moe[0].num_experts == 2


def test_tied_parameters_counted_once() -> None:
    model = nn.Module()
    shared = nn.Parameter(torch.zeros(10, 10))
    model.a = nn.Linear(10, 10, bias=False)
    model.a.weight = shared
    model.b = nn.Linear(10, 10, bias=False)
    model.b.weight = shared
    assert count_parameters(model) == 100
    assert tied_parameter_names(model)
