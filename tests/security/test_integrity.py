from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from murdok_model_forge.artifacts.integrity import verify_artifact
from murdok_model_forge.artifacts.manifests import build_manifest, write_manifest
from murdok_model_forge.core.contracts import GateStatus, Operation
from murdok_model_forge.core.errors import IntegrityError
from murdok_model_forge.core.hashing import sha256_model_dir

pytestmark = pytest.mark.security


def _artifact(tmp_path: Path) -> Path:
    directory = tmp_path / "artifact"
    directory.mkdir()
    save_file({"w": torch.zeros(4, 4)}, str(directory / "model.safetensors"))
    digest = sha256_model_dir(directory)
    manifest = build_manifest(
        model_id="art_test",
        parent_model_id=None,
        operation=Operation.EXPORT,
        architecture="test",
        source_hash="a" * 64,
        artifact_hash=digest,
        parameters_before=16,
        parameters_after=16,
        bytes_before=64,
        bytes_after=64,
        transformations=[],
        evaluation={},
        hardware={},
        dependencies={},
        seed=42,
        quality_gate=GateStatus.PASS,
    )
    write_manifest(directory / "manifest.json", manifest)
    return directory


def test_valid_artifact(tmp_path: Path) -> None:
    result = verify_artifact(_artifact(tmp_path))
    assert result["valid"] is True


def test_hash_mismatch(tmp_path: Path) -> None:
    directory = _artifact(tmp_path)
    save_file({"w": torch.ones(4, 4)}, str(directory / "model.safetensors"))
    with pytest.raises(IntegrityError):
        verify_artifact(directory)
