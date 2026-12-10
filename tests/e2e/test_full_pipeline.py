from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.artifacts.export import load_forge_artifact
from murdok_model_forge.core.contracts import ModelState
from murdok_model_forge.inference.engine import generate
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.e2e


def test_full_lifecycle(service: ForgeService, imported_model: str) -> None:
    record = service.get_model(imported_model)
    assert record.state is ModelState.INSPECTED

    baseline = service.evaluate_model(
        imported_model, reference_id=imported_model, config=service._eval_config(quick=True)
    )
    assert baseline.gate is not None and baseline.gate.status.value == "PASS"

    ablation = service.run_ablation(imported_model, profile="CONSERVATIVE")
    working_id = imported_model
    if ablation["accepted"]:
        working_id = ablation["candidate"]["model_id"]
    working = service.get_model(working_id)
    assert working.state in (ModelState.ABLITERATED, ModelState.BASELINE_VALIDATED)

    compression = service.run_compression(working_id, strategy="QUALITY_FIRST")
    assert "gate" in compression
    if compression["accepted"]:
        working_id = compression["candidate"]["model_id"]
        assert service.get_model(working_id).state is ModelState.COMPRESSED

    if not service.get_model(working_id).validated:
        service.evaluate_model(
            working_id, reference_id=imported_model, config=service._eval_config(quick=True)
        )

    exported = service.export(working_id)
    assert Path(exported["path"]).exists()
    loaded = load_forge_artifact(Path(exported["path"]))
    result = generate(loaded.model, loaded.tokenizer, "The forge", max_new_tokens=3)
    assert result.generated_tokens == 3
    assert result.tokens_per_second > 0
    assert service.verify_artifact(exported["artifact_id"])["valid"] is True

    dashboard = service.dashboard()
    assert dashboard["models"] >= 1
    assert dashboard["total_bytes"] > 0
