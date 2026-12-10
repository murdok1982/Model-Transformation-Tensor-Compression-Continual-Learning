from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import validate

from murdok_model_forge.artifacts.manifests import (
    build_manifest,
    manifest_schema,
    validate_manifest,
)
from murdok_model_forge.artifacts.store import ArtifactStore
from murdok_model_forge.core.contracts import GateStatus, Operation
from murdok_model_forge.core.errors import ConflictError, ValidationError

pytestmark = pytest.mark.unit


def _manifest():
    return build_manifest(
        model_id="mdl_test",
        parent_model_id="mdl_parent",
        operation=Operation.COMPRESSION,
        architecture="LlamaForCausalLM",
        source_hash="a" * 64,
        artifact_hash="b" * 64,
        parameters_before=1000,
        parameters_after=500,
        bytes_before=4000,
        bytes_after=2000,
        transformations=[{"kind": "mpo"}],
        evaluation={"perplexity": 10.0},
        hardware={"cpu": "test"},
        dependencies={"torch": "2.x"},
        seed=42,
        quality_gate=GateStatus.PASS,
        representation="mpo",
    )


def test_manifest_schema() -> None:
    manifest = _manifest()
    payload = manifest.model_dump(mode="json")
    validate(instance=payload, schema=manifest_schema())
    assert manifest.quality_gate is GateStatus.PASS
    assert manifest.compression_ratio == 2.0
    parsed = validate_manifest(payload)
    assert parsed.model_id == "mdl_test"


def test_invalid_manifest_rejected() -> None:
    payload = _manifest().model_dump(mode="json")
    payload["source_hash"] = "short"
    with pytest.raises(ValidationError):
        validate_manifest(payload)
    payload = _manifest().model_dump(mode="json")
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        validate_manifest(payload)


def test_immutable_artifact_id(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "exports")
    path = store.path_for("art_one", create=True)
    (path / "model.safetensors").write_bytes(b"bytes")
    store.write_manifest("art_one", _manifest())
    assert store.read_manifest("art_one").model_id == "mdl_test"
    with pytest.raises(ConflictError):
        store.path_for("art_one", create=True)
    assert len(store.list()) == 1
    with pytest.raises(ConflictError):
        store.remove("art_one")


def test_manifest_json_roundtrip(tmp_path: Path) -> None:
    from murdok_model_forge.artifacts.manifests import load_manifest, write_manifest

    path = tmp_path / "manifest.json"
    original = _manifest()
    write_manifest(path, original)
    loaded = load_manifest(path)
    assert loaded.artifact_hash == original.artifact_hash
    assert json.loads(path.read_text())["schema_version"] == "1.0"
