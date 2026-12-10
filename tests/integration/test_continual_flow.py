from __future__ import annotations

import types
from pathlib import Path

import pytest

from murdok_model_forge.continual.verifier import VerifierRegistry, default_arithmetic_curriculum
from murdok_model_forge.continual.wake import WakeConfig, run_wake
from murdok_model_forge.core.contracts import GateReport, GateStatus, ModelState
from murdok_model_forge.core.hashing import sha256_artifact_dir
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.integration


def _scripted_generator(tasks):
    correct = {task.prompt: str(task.expected) for task in tasks}

    def generate(prompts: list[str], group_size: int) -> list[str]:
        outputs: list[str] = []
        for prompt in prompts:
            outputs.append(correct[prompt])
            outputs.extend(["not a number"] * (group_size - 1))
        return outputs

    return generate


def _seed_memory(service: ForgeService) -> None:
    tasks = default_arithmetic_curriculum()[:3]
    loaded = service.load_record(service.get_model(service.registry.list_models()[0].model_id))
    report = run_wake(
        loaded.model,
        loaded.tokenizer,
        tasks,
        service.memory,
        config=WakeConfig(group_size=3, min_success=0.15, max_success=0.85),
        verifier=VerifierRegistry(),
        generate_fn=_scripted_generator(tasks),
    )
    assert report.tasks_in_frontier == 3
    assert report.episodes_added == 3
    assert service.memory.count() == 3


def test_wake_filters_by_verifier(service: ForgeService, imported_model: str) -> None:
    tasks = default_arithmetic_curriculum()[:2]
    loaded = service.load_record(service.get_model(imported_model))
    report = run_wake(
        loaded.model,
        loaded.tokenizer,
        tasks,
        service.memory,
        config=WakeConfig(group_size=2, min_success=0.0, max_success=1.0),
        verifier=VerifierRegistry(),
        generate_fn=lambda prompts, group_size: ["wrong"] * group_size,
    )
    assert report.episodes_added == 0
    assert report.accepted == 0
    assert report.candidates_verified == 4

    report = run_wake(
        loaded.model,
        loaded.tokenizer,
        tasks,
        service.memory,
        config=WakeConfig(group_size=2, min_success=0.0, max_success=1.0),
        verifier=VerifierRegistry(),
        generate_fn=_scripted_generator(tasks),
    )
    assert report.episodes_added == 2
    assert report.accepted == 2
    assert service.memory.count() == 2


def test_consolidation_promotes_and_rolls_back(service: ForgeService, imported_model: str) -> None:
    _seed_memory(service)
    base_hash = service.get_model(imported_model).sha256
    result = service.sleep(
        imported_model,
        rank=2,
        epochs=1,
        learning_rate=1e-3,
        trim_quantile=0.0,
        merge_eta=0.5,
        max_steps=4,
    )
    assert result["gate"] is not None
    if result["accepted"]:
        candidate = service.get_model(result["candidate"]["model_id"])
        assert candidate.state is ModelState.CONSOLIDATED
        assert candidate.parameters == service.get_model(imported_model).parameters
        checkpoints = service.registry.checkpoints(candidate.model_id)
        assert checkpoints
        rollback = service.rollback(candidate.model_id)
        restored = service.get_model(rollback["restored"]["model_id"])
        assert restored.state is ModelState.ROLLED_BACK
        assert restored.sha256 == checkpoints[0].sha256
        assert sha256_artifact_dir(Path(rollback["restored"]["source"])) == checkpoints[0].sha256
    else:
        assert result["candidate"] is None
        assert service.get_model(imported_model).sha256 == base_hash


def test_failed_gate_preserves_base(service: ForgeService, imported_model: str, monkeypatch) -> None:
    _seed_memory(service)
    base_hash = service.get_model(imported_model).sha256
    children_before = len(service.registry.children(imported_model))

    def forced_fail(*args, **kwargs):
        return types.SimpleNamespace(
            gate=GateReport(
                status=GateStatus.FAIL,
                checks=[],
                notes=["forced failure for the regression test"],
            )
        )

    monkeypatch.setattr("murdok_model_forge.services.compare", forced_fail)
    result = service.sleep(imported_model, rank=2, max_steps=2, learning_rate=1e-3)
    assert result["accepted"] is False
    assert result["candidate"] is None
    assert service.get_model(imported_model).sha256 == base_hash
    assert len(service.registry.children(imported_model)) == children_before
