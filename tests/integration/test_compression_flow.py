from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from murdok_model_forge.compression.mpo import MPOLinear
from murdok_model_forge.compression.surgeon import compress_model
from murdok_model_forge.recovery.distillation import DistillationConfig, distill
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.integration


def test_surgeon_replaces_only_planned(service: ForgeService, imported_model: str) -> None:
    record = service.get_model(imported_model)
    loaded = service.load_record(record)
    plan_payload = service.compression_plan(imported_model, strategy="BALANCED")
    plan = service._plan_from_payload(plan_payload["plan"])
    before = dict(loaded.model.named_modules())
    report = compress_model(loaded.model, plan)
    after = dict(loaded.model.named_modules())
    assert report.replaced
    assert report.parameters_after < report.parameters_before
    planned = {entry.name for entry in plan.entries}
    for name in planned:
        assert isinstance(after[name], MPOLinear)
    for name, module in before.items():
        if isinstance(module, nn.Linear) and name not in planned:
            assert isinstance(after[name], nn.Linear), name
            assert after[name] is module


def test_metrics_separated(service: ForgeService, imported_model: str) -> None:
    result = service.run_compression(imported_model, strategy="BALANCED")
    assert "parameters_before" in result["metrics"]
    assert "parameters_after" in result["metrics"]
    assert "latency_before_ms" in result["metrics"]
    assert "latency_after_ms" in result["metrics"]
    assert result["gate"]["status"] in ("PASS", "FAIL", "INCONCLUSIVE")
    if result["accepted"]:
        assert result["candidate"]["state"] == "COMPRESSED"
        assert result["metrics"]["artifact_bytes_after"] > 0
        assert result["metrics"]["artifact_ratio"] > 0
    else:
        assert result["candidate"] is None
        assert service.get_model(imported_model).state.value == "INSPECTED"


def test_distillation_runs(service: ForgeService, imported_model: str, tmp_path: Path) -> None:
    record = service.get_model(imported_model)
    teacher = service.load_record(record)
    student = service.load_record(record)
    texts = ["The forge stores every model version with a cryptographic hash."]
    distilled, report = distill(
        student.model,
        teacher.model,
        student.tokenizer,
        texts,
        config=DistillationConfig(steps=2, learning_rate=1e-3, max_length=32),
    )
    assert report.steps == 2
    assert torch.isfinite(torch.tensor(report.loss_end))
    with torch.no_grad():
        logits = distilled(
            input_ids=student.tokenizer(texts[0], return_tensors="pt")["input_ids"]
        ).logits
    assert torch.isfinite(logits).all()
