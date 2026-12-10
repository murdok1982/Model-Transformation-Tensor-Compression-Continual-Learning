"""API request/response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ImportRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, max_length=160)
    copy_files: bool = True

    @field_validator("path")
    @classmethod
    def _no_null(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Path contains a null byte.")
        return value


class EvaluationRequest(BaseModel):
    model_id: str
    reference_id: str | None = None
    suites: list[Literal["perplexity", "capability", "safety"]] | None = None
    quick: bool = False


class AblationRequest(BaseModel):
    model_id: str
    profile: Literal["CONSERVATIVE", "BALANCED", "RESEARCH", "CUSTOM"] = "BALANCED"
    overrides: dict[str, Any] | None = None
    positive_prompts: list[str] | None = None
    negative_prompts: list[str] | None = None
    background: bool = False


class CompressionRequest(BaseModel):
    model_id: str
    strategy: Literal[
        "QUALITY_FIRST", "BALANCED", "MEMORY_FIRST", "LATENCY_FIRST", "CUSTOM_BUDGET"
    ] = "BALANCED"
    target_reduction: float | None = Field(default=None, ge=0.0, lt=1.0)
    parameter_budget: int | None = Field(default=None, ge=1)
    max_rank: int | None = Field(default=None, ge=1, le=512)
    order: int | None = Field(default=None, ge=2, le=6)
    quantization: Literal["none", "fp16", "bf16", "int8"] = "none"
    persist: bool = True
    background: bool = False


class RecoveryRequest(BaseModel):
    model_id: str
    steps: int = Field(default=12, ge=1, le=2000)
    learning_rate: float = Field(default=3e-4, gt=0.0, le=1.0)
    trainable: Literal["all", "last_linear"] = "all"


class ExperienceRequest(BaseModel):
    task: dict[str, Any]
    candidate: str = Field(min_length=1, max_length=20000)
    reward: float = Field(default=1.0, ge=0.0, le=1.0)
    domain: str = Field(default="manual", max_length=80)


class WakeRequest(BaseModel):
    model_id: str
    group_size: int = Field(default=4, ge=1, le=16)
    max_new_tokens: int = Field(default=12, ge=1, le=256)


class SleepRequest(BaseModel):
    model_id: str
    rank: int = Field(default=4, ge=1, le=64)
    epochs: int = Field(default=1, ge=1, le=10)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=1.0)
    trim_quantile: float = Field(default=0.5, ge=0.0, lt=1.0)
    merge_eta: float = Field(default=0.5, ge=0.0, le=1.0)
    ogd_rank: int = Field(default=2, ge=1, le=32)
    max_steps: int = Field(default=12, ge=1, le=500)


class FisherRequest(BaseModel):
    model_id: str
    rank: int = Field(default=4, ge=1, le=64)


class RollbackRequest(BaseModel):
    model_id: str
    checkpoint_id: str | None = None


class ExportRequest(BaseModel):
    model_id: str
    representation: Literal["dense", "mpo", "auto"] = "auto"
    quantization: Literal["none", "fp16", "bf16", "int8"] = "none"


class GenerateRequest(BaseModel):
    model_id: str
    prompt: str = Field(min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=64, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=3.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    seed: int = 42


class CompareRequest(BaseModel):
    model_ids: list[str] = Field(min_length=2, max_length=4)
    prompt: str = Field(min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=32, ge=1, le=512)


class PipelineStageRequest(BaseModel):
    name: Literal["evaluate", "ablate", "compress", "recover", "export"]
    config: dict[str, Any] = Field(default_factory=dict)


class PipelineRequest(BaseModel):
    model_id: str
    stages: list[PipelineStageRequest] = Field(min_length=1, max_length=12)
    continue_on_error: bool = False


class ConfirmRequest(BaseModel):
    confirm: bool = False


__all__ = [
    "AblationRequest",
    "CompareRequest",
    "CompressionRequest",
    "ConfirmRequest",
    "EvaluationRequest",
    "ExperienceRequest",
    "ExportRequest",
    "FisherRequest",
    "GenerateRequest",
    "ImportRequest",
    "PipelineRequest",
    "PipelineStageRequest",
    "RecoveryRequest",
    "RollbackRequest",
    "SleepRequest",
    "WakeRequest",
]
