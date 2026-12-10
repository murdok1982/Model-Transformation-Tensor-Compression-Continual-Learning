from __future__ import annotations

from pathlib import Path

import pytest
import torch

from murdok_model_forge.ablation.capture import (
    LastTokenActivationCollector,
    collect_activations,
    last_token_indices,
)
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.unit


def test_hooks_removed_on_exception(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    blocks = tuple(loaded.model.model.layers)
    collector = LastTokenActivationCollector(blocks, [0, 1])
    assert collector.active_handles == 2
    with pytest.raises(RuntimeError), collector:
        raise RuntimeError("boom")
    assert collector.active_handles == 0


def test_last_token_indices() -> None:
    right = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    assert last_token_indices(right).tolist() == [2, 1]
    left = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
    assert last_token_indices(left).tolist() == [4, 4]


def test_collect_activations(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    activations = collect_activations(
        loaded.model,
        loaded.tokenizer,
        ["The forge stores hashes.", "Measure the baseline first."],
        [0, 1],
        max_length=32,
        batch_size=2,
    )
    assert set(activations) == {0, 1}
    assert activations[0].shape == (2, 32)
    assert torch.isfinite(activations[0]).all()
