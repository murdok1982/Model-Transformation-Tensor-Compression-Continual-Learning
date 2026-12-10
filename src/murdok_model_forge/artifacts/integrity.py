"""Artifact integrity verification."""

from __future__ import annotations

from pathlib import Path

from ..core.errors import IntegrityError
from ..core.hashing import sha256_artifact_dir
from .manifests import load_manifest


def verify_artifact(directory: Path) -> dict[str, object]:
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise IntegrityError("Artifact has no manifest.")
    manifest = load_manifest(manifest_path)
    actual = sha256_artifact_dir(directory)
    valid = actual == manifest.artifact_hash
    if not valid:
        raise IntegrityError(
            "Artifact hash does not match its manifest.",
            hint="The artifact was modified or corrupted; do not load it.",
            context={"expected": manifest.artifact_hash[:12], "actual": actual[:12]},
        )
    return {
        "valid": True,
        "artifact_hash": actual,
        "model_id": manifest.model_id,
        "files_verified": True,
    }


__all__ = ["verify_artifact"]
