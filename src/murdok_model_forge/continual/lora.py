"""Ephemeral low-rank adapters (LoRA) implemented in-house.

For a frozen base layer ``W`` and adapter ``A, B``:

    W_eff = W + (alpha / r) B A

The adapter is a temporary plasticity device. After consolidation the delta is
merged and the adapter is reset, so the parameter count never grows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from ..core.errors import ShapeError, ValidationError


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValidationError("LoRA rank must be >= 1.")
        if rank > min(base.in_features, base.out_features):
            raise ValidationError("LoRA rank cannot exceed the layer dimensions.")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        update = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return base_out + update * self.scaling

    def merge(self) -> torch.Tensor:
        """Fold the delta into the frozen base and zero the adapter."""
        with torch.no_grad():
            self.base.weight.add_(self.delta().to(self.base.weight.dtype))
        self.reset()
        return self.base.weight

    def reset(self) -> None:
        with torch.no_grad():
            self.lora_B.zero_()
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.3f}"


def _set_module(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def default_targets(model: nn.Module, *, max_layers: int | None = None) -> list[str]:
    """Residual output projections; falls back to all square linears."""
    from ..models.adapters import discover_projections

    names: list[str] = []
    try:
        blueprint = discover_projections(model)
        module_map = {id(module): name for name, module in model.named_modules()}
        for spec in blueprint.targets(("attn_out", "mlp_out")):
            name = module_map.get(id(spec.module))
            if name:
                names.append(name)
    except Exception:
        names = []
    if not names:
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module.in_features == module.out_features:
                names.append(name)
    unique: list[str] = []
    for name in names:
        if name not in unique:
            unique.append(name)
    if max_layers is not None:
        unique = unique[-max_layers:]
    return unique


@dataclass
class LoRAAdapter:
    model: nn.Module
    targets: list[str]
    rank: int
    alpha: float
    modules: dict[str, LoRALinear] = field(default_factory=dict)

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in self.modules.values():
            params.extend([module.lora_A, module.lora_B])
        return params

    def named_parameters(self) -> dict[str, nn.Parameter]:
        result: dict[str, nn.Parameter] = {}
        for name, module in self.modules.items():
            result[f"{name}.lora_A"] = module.lora_A
            result[f"{name}.lora_B"] = module.lora_B
        return result
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def deltas(self) -> dict[str, torch.Tensor]:
        return {name: module.delta().detach() for name, module in self.modules.items()}

    def zero(self) -> None:
        for module in self.modules.values():
            module.reset()

    def merge_all(self) -> None:
        for module in self.modules.values():
            module.merge()

    def state_dict(self) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for name, module in self.modules.items():
            state[f"{name}.A"] = module.lora_A.detach().cpu()
            state[f"{name}.B"] = module.lora_B.detach().cpu()
        return state

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(self.state_dict(), str(path))
        return path

    def load(self, path: Path) -> None:
        state = load_file(str(path))
        for name, module in self.modules.items():
            module.lora_A.data.copy_(state[f"{name}.A"].to(module.lora_A.device))
            module.lora_B.data.copy_(state[f"{name}.B"].to(module.lora_B.device))

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling": self.scaling,
            "trainable_parameters": self.parameter_count(),
        }


def attach_lora(
    model: nn.Module,
    *,
    targets: list[str] | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    max_layers: int | None = 8,
) -> LoRAAdapter:
    targets = targets or default_targets(model, max_layers=max_layers)
    if not targets:
        raise ValidationError("No LoRA target layers were found.")
    modules: dict[str, LoRALinear] = {}
    for name in targets:
        module = dict(model.named_modules()).get(name)
        if not isinstance(module, nn.Linear):
            raise ShapeError(f"LoRA target is not an nn.Linear: {name}")
        wrapper = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        _set_module(model, name, wrapper)
        modules[name] = wrapper
    return LoRAAdapter(model=model, targets=targets, rank=rank, alpha=alpha, modules=modules)


def apply_delta(model: nn.Module, deltas: dict[str, torch.Tensor]) -> None:
    """Add pre-validated deltas to base linear layers of a candidate model."""
    modules = dict(model.named_modules())
    for name, delta in deltas.items():
        module = modules.get(name)
        if not isinstance(module, nn.Linear):
            raise ShapeError(f"Delta target is not an nn.Linear: {name}")
        if tuple(delta.shape) != tuple(module.weight.shape):
            raise ShapeError(f"Delta shape mismatch for {name}.")
        if not torch.isfinite(delta).all():
            raise ValidationError(f"Delta for {name} contains NaN/Inf.")
        with torch.no_grad():
            module.weight.add_(delta.to(module.weight.device, module.weight.dtype))


def delta_norms(deltas: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(delta.norm().item()) for name, delta in deltas.items()}


__all__ = [
    "LoRAAdapter",
    "LoRALinear",
    "apply_delta",
    "attach_lora",
    "default_targets",
    "delta_norms",
]
