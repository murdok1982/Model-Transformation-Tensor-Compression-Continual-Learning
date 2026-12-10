from __future__ import annotations

from pathlib import Path

import pytest
import torch

from murdok_model_forge.continual.fisher import (
    fisher_diagonal,
    fisher_summary,
    load_fisher,
    save_fisher,
    update_fisher,
)
from murdok_model_forge.continual.lora import attach_lora
from murdok_model_forge.evaluation.metrics import token_batches
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.numerical


def test_nonnegative_and_decay(tmp_path: Path, tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    adapter = attach_lora(loaded.model, rank=2, alpha=4.0, max_layers=2)
    batches = token_batches(
        loaded.tokenizer,
        ["The forge stores hashes.", "Anchors preserve capabilities."],
        max_length=32,
        batch_size=1,
    )
    fisher = fisher_diagonal(
        loaded.model,
        batches,
        parameters=list(adapter.named_parameters().items()),
    )
    assert fisher
    assert all(float(tensor.min()) >= 0.0 for tensor in fisher.values())
    assert fisher_summary(fisher)["tensors"] >= 2

    updated = update_fisher(fisher, {key: value * 2 for key, value in fisher.items()}, decay=0.5)
    for key in fisher:
        expected = 0.5 * fisher[key] + 0.5 * fisher[key] * 2
        assert torch.allclose(updated[key], expected, atol=1e-6)

    path = tmp_path / "fisher.safetensors"
    save_fisher(fisher, path)
    restored = load_fisher(path)
    assert set(restored) == set(fisher)
