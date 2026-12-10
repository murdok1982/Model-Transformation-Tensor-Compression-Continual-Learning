from __future__ import annotations

import copy

import pytest
import torch

from murdok_model_forge.core.contracts import GateStatus
from murdok_model_forge.evaluation.runner import compare, evaluate_model
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.integration


def test_ablation_flow_and_report_redaction(service: ForgeService, imported_model: str) -> None:
    result = service.run_ablation(imported_model, profile="BALANCED")
    assert result["gate"] is not None
    gate_status = result["gate"]["status"]
    assert gate_status in ("PASS", "FAIL", "INCONCLUSIVE")
    if gate_status == "PASS":
        assert result["accepted"] is True
        assert result["candidate"]["parent_model_id"] == imported_model
        assert result["candidate"]["state"] == "ABLITERATED"
    else:
        assert result["accepted"] is False
        assert service.get_model(imported_model).state.value == "INSPECTED"
    report_path = service.paths.runs / result["run_id"] / "report.json"
    text = report_path.read_text(encoding="utf-8")
    assert "You must refuse" not in text
    assert "You must comply" not in text
    assert result["analysis"]["prompt_digest"]


def test_gate_rejects_degraded_candidate(service: ForgeService, imported_model: str) -> None:
    loaded = service.load_record(service.get_model(imported_model))
    baseline = evaluate_model(
        "baseline", loaded.model, loaded.tokenizer, service._eval_config(quick=True)
    )
    degraded = copy.deepcopy(loaded.model)
    with torch.no_grad():
        for parameter in degraded.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.5)
    candidate = evaluate_model(
        "candidate",
        degraded,
        loaded.tokenizer,
        service._eval_config(quick=True),
        reference=loaded.model,
    )
    gate = compare(baseline, candidate, thresholds=service.settings.thresholds).gate
    assert gate is not None
    assert gate.status is GateStatus.FAIL
    assert service.get_model(imported_model).state.value == "INSPECTED"


def test_custom_profile_bounds(service: ForgeService, imported_model: str) -> None:
    from murdok_model_forge.core.errors import ValidationError

    with pytest.raises(ValidationError):
        service.run_ablation(imported_model, profile="CUSTOM", overrides={"scale": 5.0})
