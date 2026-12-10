"""Pydantic contracts shared by every subsystem.

These models are the single source of truth for what the API, registry, CLI and
UI exchange. JSON Schemas are generated from them (see ``scripts/export_schemas.py``).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class ModelState(StrEnum):
    IMPORTED = "IMPORTED"
    INSPECTED = "INSPECTED"
    BASELINE_VALIDATED = "BASELINE_VALIDATED"
    ABLITERATED = "ABLITERATED"
    COMPRESSED = "COMPRESSED"
    RECOVERED = "RECOVERED"
    LEARNING_CANDIDATE = "LEARNING_CANDIDATE"
    CONSOLIDATED = "CONSOLIDATED"
    VALIDATED = "VALIDATED"
    EXPORTED = "EXPORTED"
    REJECTED = "REJECTED"
    ROLLED_BACK = "ROLLED_BACK"


class GateStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class MetricStatus(StrEnum):
    MEASURED = "measured"
    ESTIMATED = "estimated"
    NOT_AVAILABLE = "not_available"


class Operation(StrEnum):
    IMPORT = "import"
    INSPECTION = "inspection"
    BASELINE_EVALUATION = "baseline_evaluation"
    ABLATION = "ablation"
    COMPRESSION = "compression"
    QUANTIZATION = "quantization"
    RECOVERY = "recovery"
    WAKE = "wake"
    SLEEP = "sleep"
    CONSOLIDATION = "consolidation"
    ROLLBACK = "rollback"
    EXPORT = "export"


class MemorySource(StrEnum):
    VERIFIED_EXTERNAL = "verified_external"
    HUMAN = "human"
    BENCHMARK = "benchmark"
    MODEL = "model"  # never accepted into anchors
    SYNTHETIC = "synthetic"


class MetricValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float | None = None
    status: MetricStatus = MetricStatus.MEASURED
    unit: str = ""
    samples: int | None = None
    note: str | None = None


class ModelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    name: str
    architecture: str
    source: str
    parent_model_id: str | None = None
    version: int = 1
    tokenizer: str | None = None
    dtype: str = "float32"
    parameters: int = Field(ge=0)
    artifact_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)
    license: str = "unspecified"
    state: ModelState = ModelState.IMPORTED
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    validated: bool = False

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        int(value, 16)
        return value.lower()


class TransformationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("trf"))
    model_id: str
    parent_model_id: str | None = None
    operation: Operation
    config: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class CheckpointRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("chk"))
    model_id: str
    path: str
    sha256: str = Field(min_length=64, max_length=64)
    kind: Literal["base", "candidate", "consolidated", "rollback"] = "candidate"
    parent_checkpoint: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GateCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: GateStatus
    observed: float | None = None
    threshold: float | None = None
    message: str = ""


class GateReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: GateStatus = GateStatus.INCONCLUSIVE
    checks: list[GateCheck] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=utc_now)
    notes: list[str] = Field(default_factory=list)

    @property
    def blocking(self) -> list[GateCheck]:
        return [check for check in self.checks if check.status is not GateStatus.PASS]


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("eval"))
    model_id: str
    suite: str
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    gate: GateReport | None = None
    samples: int = 0
    seed: int = 42
    created_at: datetime = Field(default_factory=utc_now)
    notes: list[str] = Field(default_factory=list)


class ArtifactManifest(BaseModel):
    """Reproducible description of a transformed model artifact."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    model_id: str
    parent_model_id: str | None = None
    operation: Operation
    architecture: str
    source_hash: str = Field(min_length=64, max_length=64)
    artifact_hash: str = Field(min_length=64, max_length=64)
    parameters_before: int = Field(ge=0)
    parameters_after: int = Field(ge=0)
    bytes_before: int = Field(ge=0)
    bytes_after: int = Field(ge=0)
    transformations: list[dict[str, Any]] = Field(default_factory=list)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    dependencies: dict[str, str] = Field(default_factory=dict)
    seed: int = 42
    created_at: datetime = Field(default_factory=utc_now)
    quality_gate: GateStatus = GateStatus.INCONCLUSIVE
    representation: Literal["dense", "mpo", "quantized"] = "dense"
    dtype: str = "float32"
    notes: list[str] = Field(default_factory=list)

    @field_validator("artifact_hash", "source_hash")
    @classmethod
    def _digest(cls, value: str) -> str:
        int(value, 16)
        return value.lower()

    @property
    def compression_ratio(self) -> float:
        return self.bytes_before / self.bytes_after if self.bytes_after else 0.0


class Episode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("ep"))
    episode_hash: str
    task: dict[str, Any]
    candidates: list[str]
    rewards: list[float]
    domain: str
    source: MemorySource = MemorySource.VERIFIED_EXTERNAL
    success_rate: float = Field(ge=0.0, le=1.0)
    verified: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class MemoryStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capacity: int
    size: int
    verified: int
    domains: dict[str, int] = Field(default_factory=dict)
    oldest: datetime | None = None
    newest: datetime | None = None
    anchor_categories: dict[str, int] = Field(default_factory=dict)


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("job"))
    kind: str
    state: JobState = JobState.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None


__all__ = [
    "ArtifactManifest",
    "CheckpointRecord",
    "Episode",
    "EvaluationReport",
    "GateCheck",
    "GateReport",
    "GateStatus",
    "JobRecord",
    "JobState",
    "MemorySource",
    "MemoryStats",
    "MetricStatus",
    "MetricValue",
    "ModelRecord",
    "ModelState",
    "Operation",
    "TransformationRecord",
    "new_id",
    "utc_now",
]
