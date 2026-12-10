from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from murdok_model_forge.models.inspection import (
    count_parameters,
    linear_inventory,
    model_summary,
)
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.unit


def test_tied_parameters_counted_once() -> None:
    model = nn.Module()
    shared = nn.Parameter(torch.zeros(12, 12))
    model.a = nn.Linear(12, 12, bias=False)
    model.a.weight = shared
    model.b = nn.Linear(12, 12, bias=False)
    model.b.weight = shared
    assert count_parameters(model) == 144
    assert len(linear_inventory(model)) == 2


def test_model_summary(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    summary = model_summary(loaded)
    assert summary["architecture"] == "LlamaForCausalLM"
    assert summary["parameters"] == loaded.parameters
    assert summary["config"]["hidden_size"] == 32
