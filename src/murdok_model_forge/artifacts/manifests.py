"""Artifact manifests: creation, JSON Schema validation and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from ..core.contracts import ArtifactManifest, GateStatus, ModelRecord, Operation
from ..core.errors import IntegrityError, ValidationError
from ..core.hashing import hash_payload
from ..core.paths import atomic_write_text


def manifest_schema() -> dict[str, Any]:
    return ArtifactManifest.model_json_schema()


def build_manifest(
    *,
    model_id: str,
    parent_model_id: str | None,
    operation: Operation,
    architecture: str,
    source_hash: str,
    artifact_hash: str,
    parameters_before: int,
    parameters_after: int,
    bytes_before: int,
    bytes_after: int,
    transformations: list[dict[str, Any]],
    evaluation: dict[str, Any],
    hardware: dict[str, Any],
    dependencies: dict[str, str],
    seed: int,
    quality_gate: GateStatus,
    representation: str = "dense",
    dtype: str = "float32",
    notes: list[str] | None = None,
) -> ArtifactManifest:
    return ArtifactManifest(
        model_id=model_id,
        parent_model_id=parent_model_id,
        operation=operation,
        architecture=architecture,
        source_hash=source_hash,
        artifact_hash=artifact_hash,
        parameters_before=parameters_before,
        parameters_after=parameters_after,
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        transformations=transformations,
        evaluation=evaluation,
        hardware=hardware,
        dependencies=dependencies,
        seed=seed,
        quality_gate=quality_gate,
        representation=representation,  # type: ignore[arg-type]
        dtype=dtype,
        notes=notes or [],
    )


def validate_manifest(payload: dict[str, Any]) -> ArtifactManifest:
    try:
        return ArtifactManifest.model_validate(payload)
    except PydanticValidationError as exc:
        raise ValidationError(
            "Artifact manifest failed schema validation.",
            context={"errors": len(exc.errors())},
        ) from exc


def load_manifest(path: Path) -> ArtifactManifest:
    if not path.exists():
        raise IntegrityError("Artifact manifest is missing.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IntegrityError("Artifact manifest is not valid JSON.") from exc
    return validate_manifest(payload)


def write_manifest(path: Path, manifest: ArtifactManifest) -> Path:
    atomic_write_text(
        path,
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    )
    return path


def manifest_digest(manifest: ArtifactManifest) -> str:
    return hash_payload(manifest.model_dump(mode="json"))


def manifest_from_record(
    record: ModelRecord,
    *,
    operation: Operation,
    artifact_hash: str,
    bytes_before: int,
    transformations: list[dict[str, Any]] | None = None,
    evaluation: dict[str, Any] | None = None,
    quality_gate: GateStatus = GateStatus.INCONCLUSIVE,
    representation: str = "dense",
) -> ArtifactManifest:
    return build_manifest(
        model_id=record.model_id,
        parent_model_id=record.parent_model_id,
        operation=operation,
        architecture=record.architecture,
        source_hash=record.sha256,
        artifact_hash=artifact_hash,
        parameters_before=int(record.config.get("parameters_before", record.parameters)),
        parameters_after=record.parameters,
        bytes_before=bytes_before,
        bytes_after=record.artifact_bytes,
        transformations=transformations or [],
        evaluation=evaluation or {},
        hardware=record.hardware,
        dependencies={"python": "3.11+", "torch": "2.x"},
        seed=int(record.config.get("seed", 42)),
        quality_gate=quality_gate,
        representation=representation,
        dtype=record.dtype,
    )


__all__ = [
    "build_manifest",
    "load_manifest",
    "manifest_digest",
    "manifest_from_record",
    "manifest_schema",
    "validate_manifest",
    "write_manifest",
]
