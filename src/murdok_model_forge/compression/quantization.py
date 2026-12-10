"""Quantization with honest capability reporting.

Supported and validated in this release:

* FP16 / BF16 dtype conversion (in place on a candidate copy);
* symmetric group-wise INT8 for artifact storage, with dequantization.

GGUF/AWQ/GPTQ are **not** implemented. Requesting them raises
``NotAvailableError``; the product never writes a fake artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from ..core.errors import NotAvailableError, NumericalError

QuantMode = Literal["none", "fp16", "bf16", "int8"]


@dataclass
class Int8Quantized:
    values: torch.Tensor
    scales: torch.Tensor
    group_size: int
    shape: tuple[int, ...]
    original_dtype: torch.dtype

    @property
    def storage_bytes(self) -> int:
        return int(self.values.numel()) + int(self.scales.numel()) * 4

    def dequantize(self) -> torch.Tensor:
        values = self.values.to(torch.float32)
        scales = self.scales.to(torch.float32)
        repeated = scales.repeat_interleave(self.group_size)[: values.numel()]
        restored = values.reshape(-1) * repeated
        return restored.reshape(self.shape).to(self.original_dtype)


@dataclass
class QuantizationError:
    name: str
    mean_abs_error: float
    max_abs_error: float
    relative_error: float
    original_bytes: int
    quantized_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mean_abs_error": self.mean_abs_error,
            "max_abs_error": self.max_abs_error,
            "relative_error": self.relative_error,
            "original_bytes": self.original_bytes,
            "quantized_bytes": self.quantized_bytes,
        }


@dataclass
class QuantizationResult:
    mode: str
    tensors: dict[str, Int8Quantized] | None
    errors: list[QuantizationError]
    bytes_before: int
    bytes_after: int

    @property
    def ratio(self) -> float:
        return self.bytes_before / self.bytes_after if self.bytes_after else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "ratio": self.ratio,
            "mean_relative_error": (
                sum(item.relative_error for item in self.errors) / len(self.errors)
                if self.errors
                else 0.0
            ),
            "max_relative_error": max((item.relative_error for item in self.errors), default=0.0),
            "tensors": [item.to_dict() for item in self.errors],
        }


def quantize_int8(tensor: torch.Tensor, *, group_size: int = 64) -> Int8Quantized:
    if tensor.dim() < 2:
        raise NumericalError("INT8 quantization requires tensors with at least 2 dimensions.")
    if group_size < 1:
        raise NumericalError("group_size must be >= 1.")
    original = tensor.detach().to(torch.float32)
    flat = original.reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    groups = flat.reshape(-1, group_size)
    scales = groups.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    values = torch.round(groups / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return Int8Quantized(
        values=values,
        scales=scales,
        group_size=group_size,
        shape=tuple(original.shape),
        original_dtype=tensor.dtype,
    )


def quantize_state_dict_groupwise(
    state_dict: dict[str, torch.Tensor],
    *,
    group_size: int = 64,
    min_elements: int = 1024,
) -> tuple[dict[str, Int8Quantized], list[QuantizationError]]:
    quantized: dict[str, Int8Quantized] = {}
    errors: list[QuantizationError] = []
    for name, tensor in state_dict.items():
        if tensor.dim() < 2 or tensor.numel() < min_elements:
            continue
        if not torch.is_floating_point(tensor):
            continue
        q = quantize_int8(tensor, group_size=group_size)
        restored = q.dequantize()
        difference = (restored.float() - tensor.float()).abs()
        denominator = tensor.float().abs().mean().clamp_min(1e-12)
        errors.append(
            QuantizationError(
                name=name,
                mean_abs_error=float(difference.mean().item()),
                max_abs_error=float(difference.max().item()),
                relative_error=float((difference.mean() / denominator).item()),
                original_bytes=int(tensor.numel() * tensor.element_size()),
                quantized_bytes=q.storage_bytes,
            )
        )
        quantized[name] = q
    return quantized, errors


def quantize_model_inplace(model: nn.Module, mode: QuantMode) -> dict[str, object]:
    """Convert a candidate model's floating parameters to FP16/BF16 in place."""
    if mode == "none":
        return {"mode": "none", "changed": False}
    if mode == "int8":
        raise NotAvailableError(
            "INT8 cannot be applied in place to a live PyTorch model in this release.",
            hint="Use artifact-level INT8 export, which stores int8 values plus scales.",
        )
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mode)
    if dtype is None:
        raise NotAvailableError(f"Unknown quantization mode: {mode}")
    model.to(dtype=dtype)
    return {"mode": mode, "changed": True, "dtype": str(dtype).replace("torch.", "")}


def unsupported_format(name: str) -> None:
    raise NotAvailableError(
        f"Format '{name}' is not implemented in this release.",
        hint="Only fp16, bf16 and group-wise int8 are available. No fake artifact is produced.",
        context={"requested": name},
    )


SUPPORTED_MODES = ("none", "fp16", "bf16", "int8")
PROMISED_FORMATS = ("safetensors",)


__all__ = [
    "PROMISED_FORMATS",
    "SUPPORTED_MODES",
    "Int8Quantized",
    "QuantizationError",
    "QuantizationResult",
    "quantize_int8",
    "quantize_model_inplace",
    "quantize_state_dict_groupwise",
    "unsupported_format",
]
