from __future__ import annotations

from pathlib import Path

import pytest
import torch

from murdok_model_forge.continual.anchors import AnchorStore
from murdok_model_forge.continual.ogd import activation_basis
from murdok_model_forge.continual.sleep import (
    SleepConfig,
    build_safe_candidate,
    train_adapter,
)
from murdok_model_forge.continual.verifier import VerifierRegistry, default_arithmetic_curriculum
from murdok_model_forge.continual.wake import WakeConfig, run_wake
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.integration


def test_sleep_produces_safe_delta(tiny_model_dir: Path, tmp_path: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    from murdok_model_forge.continual.episodic import EpisodicMemory

    memory = EpisodicMemory(tmp_path / "memory.db", capacity=16)
    tasks = default_arithmetic_curriculum()[:2]
    correct = {task.prompt: str(task.expected) for task in tasks}

    def generator(prompts: list[str], group_size: int) -> list[str]:
        return [correct[prompts[0]]] + ["wrong"] * (group_size - 1)

    run_wake(
        loaded.model,
        loaded.tokenizer,
        tasks,
        memory,
        config=WakeConfig(group_size=2, min_success=0.0, max_success=1.0),
        verifier=VerifierRegistry(),
        generate_fn=generator,
    )
    anchors = AnchorStore(tmp_path / "anchors").sample(8)
    config = SleepConfig(rank=2, max_steps=3, learning_rate=1e-3, trim_quantile=0.5, merge_eta=0.5)
    adapter, _working, report = train_adapter(
        loaded.model, loaded.tokenizer, memory.all(), anchors, config=config
    )
    bases = activation_basis(
        loaded.model,
        loaded.tokenizer,
        [anchor.prompt for anchor in anchors],
        adapter.targets,
        rank=2,
        max_length=32,
    )
    outcome = build_safe_candidate(
        loaded.model, adapter, config=config, ogd_bases=bases, report=report
    )
    assert 0 < report.steps <= 3
    assert torch.isfinite(torch.tensor(report.loss_end))
    assert outcome.report.trimmed_fraction > 0.0
    assert outcome.report.delta_norms
    assert all(torch.allclose(module.lora_B, torch.zeros_like(module.lora_B)) for module in adapter.modules.values())
    changed = [
        name
        for name, parameter in outcome.candidate.named_parameters()
        if name in dict(loaded.model.named_parameters())
        and not torch.equal(parameter, dict(loaded.model.named_parameters())[name])
    ]
    assert changed
