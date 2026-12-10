from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.core.contracts import ModelState
from murdok_model_forge.core.errors import ConflictError
from murdok_model_forge.models.loader import load_model
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.integration


def test_load_tiny_model(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    assert loaded.architecture == "LlamaForCausalLM"
    assert loaded.parameters > 0
    assert loaded.quantized is False
    assert loaded.tokenizer is not None


def test_import_and_inspect(service: ForgeService, imported_model: str) -> None:
    record = service.get_model(imported_model)
    assert record.state is ModelState.INSPECTED
    assert len(record.sha256) == 64
    assert record.parameters > 0
    summary = service.inspect(imported_model)
    assert summary["config"]["hidden_size"] == 32
    assert summary["linear_layers"] >= 4
    assert summary["state"] == "INSPECTED"


def test_baseline_validation_and_export(service: ForgeService, imported_model: str) -> None:
    report = service.evaluate_model(
        imported_model,
        reference_id=imported_model,
        config=service._eval_config(quick=True),
    )
    assert report.gate is not None
    assert report.gate.status.value == "PASS"
    record = service.get_model(imported_model)
    assert record.state is ModelState.BASELINE_VALIDATED
    assert record.validated is True

    exported = service.export(imported_model)
    path = Path(exported["path"])
    assert (path / "manifest.json").exists()
    assert (path / "config.json").exists()
    assert (path / "model.safetensors").exists()
    manifest = exported["manifest"]
    assert manifest["source_hash"] == record.sha256
    assert manifest["operation"] == "export"
    assert manifest["bytes_after"] > 0


def test_delete_requires_confirmation(service: ForgeService, imported_model: str) -> None:
    with pytest.raises(ConflictError):
        service.delete_model(imported_model)
    assert service.get_model(imported_model)
    service.delete_model(imported_model, confirm=True)
    assert service.registry.count() == 0
