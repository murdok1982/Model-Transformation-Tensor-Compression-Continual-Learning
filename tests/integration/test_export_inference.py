from __future__ import annotations

from pathlib import Path

import pytest
import torch

from murdok_model_forge.artifacts.export import (
    load_forge_artifact,
    save_dense_model,
    save_mpo_artifact,
)
from murdok_model_forge.artifacts.manifests import build_manifest, write_manifest
from murdok_model_forge.compression.surgeon import compress_model
from murdok_model_forge.core.contracts import GateStatus, Operation
from murdok_model_forge.core.hashing import sha256_model_dir
from murdok_model_forge.inference.engine import generate
from murdok_model_forge.services import ForgeService

pytestmark = pytest.mark.integration


def test_export_load_generate(service: ForgeService, imported_model: str) -> None:
    report = service.evaluate_model(
        imported_model, reference_id=imported_model, config=service._eval_config(quick=True)
    )
    assert report.gate.status is GateStatus.PASS
    exported = service.export(imported_model)
    path = Path(exported["path"])
    loaded = load_forge_artifact(path)
    assert loaded.parameters > 0
    assert loaded.tokenizer is not None
    result = generate(loaded.model, loaded.tokenizer, "The forge", max_new_tokens=4)
    assert result.generated_tokens == 4
    assert result.latency_ms > 0
    assert result.tokens_per_second > 0


def test_mpo_artifact_roundtrip(service: ForgeService, imported_model: str, tmp_path: Path) -> None:
    record = service.get_model(imported_model)
    loaded = service.load_record(record)
    plan_payload = service.compression_plan(imported_model, strategy="BALANCED")
    plan = service._plan_from_payload(plan_payload["plan"])
    surgery = compress_model(loaded.model, plan)
    assert surgery.replaced
    artifact = tmp_path / "mpo-artifact"
    save_mpo_artifact(loaded.model, loaded.tokenizer, artifact)
    assert (artifact / "mpo_cores.safetensors").exists()
    assert (artifact / "mpo_plan.json").exists()
    reloaded = load_forge_artifact(artifact)
    ids = loaded.tokenizer("The forge stores", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        expected = loaded.model(input_ids=ids).logits
        observed = reloaded.model(input_ids=ids).logits
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-4)
    digest = sha256_model_dir(artifact)
    manifest = build_manifest(
        model_id="art_test",
        parent_model_id=imported_model,
        operation=Operation.EXPORT,
        architecture=record.architecture,
        source_hash=record.sha256,
        artifact_hash=digest,
        parameters_before=record.parameters,
        parameters_after=reloaded.parameters,
        bytes_before=record.artifact_bytes,
        bytes_after=sum(p.stat().st_size for p in artifact.rglob("*") if p.is_file()),
        transformations=[plan.to_dict()],
        evaluation={},
        hardware={},
        dependencies={},
        seed=42,
        quality_gate=GateStatus.INCONCLUSIVE,
        representation="mpo",
    )
    write_manifest(artifact / "manifest.json", manifest)
    assert (artifact / "manifest.json").exists()


def test_dense_artifact_roundtrip(tiny_model_dir: Path, tmp_path: Path) -> None:
    from murdok_model_forge.models.loader import load_model

    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    artifact = tmp_path / "dense"
    save_dense_model(loaded.model, loaded.tokenizer, artifact)
    reloaded = load_forge_artifact(artifact)
    assert reloaded.parameters == loaded.parameters
    result = generate(reloaded.model, reloaded.tokenizer, "hello", max_new_tokens=2)
    assert result.generated_tokens == 2
