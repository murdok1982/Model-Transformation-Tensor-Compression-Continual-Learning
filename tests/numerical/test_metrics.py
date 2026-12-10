from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from murdok_model_forge.evaluation.metrics import (
    kl_divergence,
    perplexity,
    token_batches,
)
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.numerical


def test_perplexity_reference(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    text = "The forge stores every model version with a cryptographic hash."
    result = perplexity(loaded.model, loaded.tokenizer, [text], batch_size=1, max_length=64)
    encoded = loaded.tokenizer(text, return_tensors="pt")
    ids = encoded["input_ids"]
    with torch.inference_mode():
        logits = loaded.model(input_ids=ids).logits[:, :-1, :].float()
        manual_nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
            reduction="mean",
        )
    expected = float(torch.exp(manual_nll).item())
    assert result.tokens == ids.shape[1] - 1
    assert result.perplexity == pytest.approx(expected, rel=1e-6)


def test_kl_reference(tiny_model_dir: Path) -> None:
    import copy

    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    batches = token_batches(
        loaded.tokenizer,
        ["The quick brown fox jumps over the lazy dog.", "Measure the baseline first."],
        max_length=32,
        batch_size=2,
    )
    identical = kl_divergence(loaded.model, loaded.model, batches)
    assert identical.kl_mean == pytest.approx(0.0, abs=1e-9)
    assert identical.agreement == pytest.approx(1.0)

    other = copy.deepcopy(loaded.model)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
    different = kl_divergence(loaded.model, other, batches)
    assert different.kl_mean > 0.0
    assert different.tokens > 0
    assert 0.0 <= different.agreement <= 1.0
