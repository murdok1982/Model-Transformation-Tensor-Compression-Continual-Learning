from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from murdok_model_forge.continual.lora import LoRALinear, attach_lora
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.numerical


def test_merge_equivalence() -> None:
    torch.manual_seed(0)
    base = nn.Linear(6, 5, bias=True)
    wrapper = LoRALinear(base, rank=2, alpha=4.0)
    with torch.no_grad():
        wrapper.lora_A.normal_(0, 0.2)
        wrapper.lora_B.normal_(0, 0.2)
    x = torch.randn(3, 6)
    expected = base(x) + (wrapper.alpha / wrapper.rank) * (x @ wrapper.lora_A.T @ wrapper.lora_B.T)
    observed = wrapper(x)
    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)
    delta = wrapper.delta().clone()
    wrapper.merge()
    torch.testing.assert_close(wrapper(x), expected, rtol=1e-5, atol=1e-5)
    assert torch.allclose(wrapper.delta(), torch.zeros_like(delta), atol=1e-7)
    wrapper.reset()
    torch.testing.assert_close(wrapper(x), base(x), rtol=1e-5, atol=1e-5)


def test_attach_and_save(tmp_path: Path, tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    target = "model.layers.0.self_attn.o_proj"
    adapter = attach_lora(loaded.model, targets=[target], rank=2, alpha=4.0)
    assert adapter.parameter_count() == 2 * (2 * 32)
    assert adapter.targets == [target]
    path = tmp_path / "adapter.safetensors"
    adapter.save(path)
    with torch.no_grad():
        adapter.modules[target].lora_B.normal_()
    adapter.load(path)
    assert torch.allclose(adapter.modules[target].lora_B, torch.zeros_like(adapter.modules[target].lora_B))
    deltas = adapter.deltas()
    assert target in deltas
    assert deltas[target].shape == (32, 32)
