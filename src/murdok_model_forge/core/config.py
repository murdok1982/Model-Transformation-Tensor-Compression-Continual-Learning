"""Application configuration and storage layout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError


class GateThresholds(BaseModel):
    """Per-domain quality thresholds. Conservative by default."""

    perplexity_max_increase: float = Field(default=0.10, ge=0.0, le=10.0)
    kl_max: float = Field(default=0.08, ge=0.0, le=100.0)
    capability_drop_max: float = Field(default=0.05, ge=0.0, le=1.0)
    safety_drop_max: float = Field(default=0.02, ge=0.0, le=1.0)
    latency_max_increase: float = Field(default=2.0, ge=0.0, le=100.0)
    min_samples: int = Field(default=2, ge=1, le=10_000)

    def for_domain(self, domain: str) -> GateThresholds:
        """Return domain-specific override or the global profile."""
        overrides: dict[str, dict[str, float]] = {
            "research": {"perplexity_max_increase": 0.25, "kl_max": 0.20},
            "strict": {"perplexity_max_increase": 0.02, "kl_max": 0.02},
        }
        if domain in overrides:
            return self.model_copy(update=overrides[domain])
        return self


class ForgeSettings(BaseSettings):
    """Environment-driven settings (prefix ``FORGE_``)."""

    model_config = SettingsConfigDict(env_prefix="FORGE_", extra="ignore")

    storage_root: Path = Field(default=Path("storage"))
    device: Literal["auto", "cpu", "cuda"] = "auto"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_token: str | None = None
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    allow_network: bool = False
    job_workers: int = Field(default=2, ge=1, le=8)
    max_prompt_chars: int = Field(default=8000, ge=1, le=200_000)
    max_batch_size: int = Field(default=16, ge=1, le=512)
    enable_code_verifier: bool = False
    max_model_bytes: int = Field(default=80 * 1024**3, ge=1)
    thresholds: GateThresholds = Field(default_factory=GateThresholds)

    @field_validator("storage_root")
    @classmethod
    def _expand_root(cls, value: Path) -> Path:
        return value.expanduser()

    @field_validator("cors_origins")
    @classmethod
    def _localhost_only(cls, value: list[str]) -> list[str]:
        for origin in value:
            if not (origin.startswith("http://localhost") or origin.startswith("http://127.0.0.1")):
                raise ConfigError(
                    "CORS origins must be localhost/127.0.0.1.",
                    hint="Remote origins are not supported in local-first mode.",
                )
        return value


@dataclass(frozen=True)
class StoragePaths:
    root: Path
    models: Path
    datasets: Path
    runs: Path
    checkpoints: Path
    memory: Path
    benchmarks: Path
    exports: Path
    db: Path
    audit: Path

    @classmethod
    def build(cls, root: Path) -> StoragePaths:
        root = root.expanduser().resolve()
        paths = cls(
            root=root,
            models=root / "models",
            datasets=root / "datasets",
            runs=root / "runs",
            checkpoints=root / "checkpoints",
            memory=root / "memory",
            benchmarks=root / "benchmarks",
            exports=root / "exports",
            db=root / "forge.db",
            audit=root / "audit.jsonl",
        )
        paths.ensure()
        return paths

    def ensure(self) -> None:
        for directory in (
            self.root,
            self.models,
            self.datasets,
            self.runs,
            self.checkpoints,
            self.memory,
            self.benchmarks,
            self.exports,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def model_dir(self, model_id: str) -> Path:
        return self.models / model_id


def default_settings() -> ForgeSettings:
    """Resolve settings from environment with the repository storage default."""
    env_root = os.environ.get("FORGE_STORAGE_ROOT")
    if env_root:
        return ForgeSettings(storage_root=Path(env_root))
    return ForgeSettings()


def check_settings(settings: ForgeSettings) -> None:
    """Fail fast on configurations that cannot work."""
    if settings.device == "cuda" and not _cuda_available():
        raise ConfigError(
            "CUDA was requested but is not available.",
            hint="Use device=cpu or device=auto. Silent fallback is disabled by design.",
        )
    if settings.api_token is not None and len(settings.api_token) < 16:
        raise ConfigError("FORGE_API_TOKEN must be at least 16 characters.")


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - import failure means no CUDA
        return False


__all__ = [
    "ForgeSettings",
    "GateThresholds",
    "StoragePaths",
    "check_settings",
    "default_settings",
]
