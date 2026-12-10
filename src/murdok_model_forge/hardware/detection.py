"""Hardware detection with explicit, non-silent device resolution."""

from __future__ import annotations

import platform
from typing import Literal

import psutil
import torch
from pydantic import BaseModel, Field

from ..core.errors import ConfigError

DeviceMode = Literal["CPU_ONLY", "GPU", "AUTO", "LOW_MEMORY"]


class HardwareProfile(BaseModel):
    cpu: str
    physical_cores: int = Field(ge=1)
    logical_cores: int = Field(ge=1)
    ram_total_bytes: int = Field(ge=0)
    ram_available_bytes: int = Field(ge=0)
    cuda_available: bool
    gpu_name: str | None = None
    vram_total_bytes: int = 0
    cuda_version: str | None = None
    torch_version: str
    bfloat16_supported: bool = True
    platform: str

    @property
    def ram_total_gib(self) -> float:
        return round(self.ram_total_bytes / 1024**3, 2)

    @property
    def ram_available_gib(self) -> float:
        return round(self.ram_available_bytes / 1024**3, 2)

    @property
    def vram_total_gib(self) -> float:
        return round(self.vram_total_bytes / 1024**3, 2)

    def to_public(self) -> dict[str, object]:
        return {
            "cpu": self.cpu,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "ram_total_gib": self.ram_total_gib,
            "ram_available_gib": self.ram_available_gib,
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "vram_total_gib": self.vram_total_gib,
            "cuda_version": self.cuda_version,
            "torch_version": self.torch_version,
            "platform": self.platform,
        }


def detect_hardware() -> HardwareProfile:
    memory = psutil.virtual_memory()
    cuda = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    vram = 0
    cuda_version: str | None = None
    if cuda:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram = int(props.total_memory)
        cuda_version = torch.version.cuda
    return HardwareProfile(
        cpu=platform.processor() or platform.machine() or "unknown",
        physical_cores=max(1, psutil.cpu_count(logical=False) or 1),
        logical_cores=max(1, psutil.cpu_count(logical=True) or 1),
        ram_total_bytes=int(memory.total),
        ram_available_bytes=int(memory.available),
        cuda_available=cuda,
        gpu_name=gpu_name,
        vram_total_bytes=vram,
        cuda_version=cuda_version,
        torch_version=torch.__version__,
        bfloat16_supported=True,
        platform=f"{platform.system()} {platform.release()}",
    )


def resolve_device(mode: DeviceMode, hardware: HardwareProfile | None = None) -> torch.device:
    """Resolve a device mode, failing loudly when GPU was explicitly requested."""
    hardware = hardware or detect_hardware()
    if mode == "CPU_ONLY":
        return torch.device("cpu")
    if mode == "GPU":
        if not hardware.cuda_available:
            raise ConfigError(
                "GPU mode requested but CUDA is unavailable.",
                hint="Use AUTO or CPU_ONLY. The forge will not silently fall back.",
            )
        return torch.device("cuda")
    if mode in ("AUTO", "LOW_MEMORY"):
        return torch.device("cuda" if hardware.cuda_available else "cpu")
    raise ConfigError(f"Unknown device mode: {mode}")


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ConfigError(f"Unsupported dtype: {name}")
    dtype = mapping[name]
    if device.type == "cpu" and dtype == torch.float16:
        raise ConfigError(
            "float16 inference on CPU is not supported reliably.",
            hint="Use float32 or bfloat16 on CPU.",
        )
    return dtype


def rss_bytes() -> int:
    try:
        return int(psutil.Process().memory_info().rss)
    except psutil.Error:  # pragma: no cover - defensive
        return 0


__all__ = [
    "DeviceMode",
    "HardwareProfile",
    "detect_hardware",
    "resolve_device",
    "resolve_dtype",
    "rss_bytes",
]
