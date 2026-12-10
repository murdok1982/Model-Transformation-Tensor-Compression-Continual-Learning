"""Immutable artifact store under the configured storage root."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from ..core.contracts import ArtifactManifest
from ..core.errors import ConflictError, NotFoundError
from ..core.hashing import sha256_file
from .manifests import load_manifest, write_manifest

logger = logging.getLogger(__name__)


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path_for(self, artifact_id: str, *, create: bool = False) -> Path:
        if not artifact_id or any(char in artifact_id for char in "/\\\x00"):
            raise NotFoundError("Invalid artifact id.")
        path = self.root / artifact_id
        if create:
            if path.exists():
                raise ConflictError(
                    f"Artifact id already exists: {artifact_id}",
                    hint="Artifact ids are immutable; create a new version.",
                )
            path.mkdir(parents=True)
        elif not path.exists():
            raise NotFoundError(f"Artifact not found: {artifact_id}")
        return path

    def write_manifest(self, artifact_id: str, manifest: ArtifactManifest) -> Path:
        directory = self.path_for(artifact_id)
        return write_manifest(directory / "manifest.json", manifest)

    def read_manifest(self, artifact_id: str) -> ArtifactManifest:
        return load_manifest(self.path_for(artifact_id) / "manifest.json")

    def list(self) -> list[ArtifactManifest]:
        manifests: list[ArtifactManifest] = []
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir():
                continue
            path = directory / "manifest.json"
            if path.exists():
                try:
                    manifests.append(load_manifest(path))
                except Exception as exc:
                    logger.warning("Skipping manifest %s: %s", path, type(exc).__name__)
                    continue
        return manifests

    def verify(self, artifact_id: str) -> dict[str, object]:
        directory = self.path_for(artifact_id)
        manifest = self.read_manifest(artifact_id)
        files = sorted(
            path for path in directory.rglob("*") if path.is_file() and path.name != "manifest.json"
        )
        # Verify a sidecar digest if present; otherwise hash the weight files.
        from ..core.hashing import sha256_artifact_dir

        try:
            actual = sha256_artifact_dir(directory)
        except FileNotFoundError:
            actual = sha256_file(sorted(files)[0]) if files else ""
        return {
            "artifact_id": artifact_id,
            "expected_hash": manifest.artifact_hash,
            "actual_hash": actual,
            "valid": actual == manifest.artifact_hash,
            "files": len(files),
        }

    def remove(self, artifact_id: str, *, confirm: bool = False) -> None:
        if not confirm:
            raise ConflictError("Artifact deletion requires explicit confirmation.")
        directory = self.path_for(artifact_id)
        shutil.rmtree(directory)


__all__ = ["ArtifactStore"]
