"""Model surgery: replace planned ``nn.Linear`` layers with ``MPOLinear``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..core.errors import ShapeError
from .mpo import MPOLinear
from .rank_planner import LayerPlan, RankPlan
from .tensorize import choose_shape
from .tt_svd import RankSpec


@dataclass
class SurgeryReport:
    replaced: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    parameters_before: int
    parameters_after: int

    @property
    def reduction(self) -> float:
        return (
            1.0 - self.parameters_after / self.parameters_before
            if self.parameters_before
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "replaced": self.replaced,
            "skipped": self.skipped,
            "parameters_before": self.parameters_before,
            "parameters_after": self.parameters_after,
            "reduction": self.reduction,
            "replaced_count": len(self.replaced),
            "skipped_count": len(self.skipped),
        }


def _set_module(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    if not hasattr(parent, parts[-1]):
        raise ShapeError(f"Module path does not exist: {path}")
    setattr(parent, parts[-1], new_module)


def _count_parameters(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        pointer = parameter.data_ptr()
        if pointer in seen:
            continue
        seen.add(pointer)
        total += int(parameter.numel())
    return total


def compress_model(
    model: nn.Module,
    plan: RankPlan,
    *,
    work_dtype: torch.dtype | None = None,
) -> SurgeryReport:
    """Apply ``plan`` in place. Only planned linears are touched."""
    before = _count_parameters(model)
    replaced: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for entry in plan.entries:
        module = dict(model.named_modules()).get(entry.name)
        if module is None:
            skipped.append({"name": entry.name, "reason": "module_not_found"})
            continue
        if not isinstance(module, nn.Linear):
            skipped.append({"name": entry.name, "reason": f"not_linear:{type(module).__name__}"})
            continue
        if entry.params >= entry.dense_params:
            skipped.append(
                {
                    "name": entry.name,
                    "reason": "no_parameter_reduction",
                    "params": entry.params,
                    "dense_params": entry.dense_params,
                }
            )
            continue
        shape = choose_shape(module.out_features, module.in_features, entry.order)
        weight = module.weight.detach()
        spec = RankSpec(policy="fixed", max_rank=max(1, entry.rank))
        bias = module.bias.detach() if module.bias is not None else None
        try:
            layer, result = MPOLinear.from_weight(
                weight,
                shape,
                spec,
                bias=bias,
            )
        except Exception as exc:
            skipped.append({"name": entry.name, "reason": f"decomposition_failed:{type(exc).__name__}"})
            continue
        if work_dtype is not None:
            layer = layer.to(work_dtype)
        _set_module(model, entry.name, layer)
        replaced.append(
            {
                "name": entry.name,
                "rank": entry.rank,
                "order": entry.order,
                "params": int(layer.weight_numel),
                "dense_params": entry.dense_params,
                "relative_error": result.relative_error,
                "ranks": list(result.ranks),
                "parameter_reduction": 1.0 - layer.weight_numel / entry.dense_params,
            }
        )

    after = _count_parameters(model)
    return SurgeryReport(
        replaced=replaced,
        skipped=skipped,
        parameters_before=before,
        parameters_after=after,
    )


def mpo_inventory(model: nn.Module) -> list[dict[str, Any]]:
    entries = []
    for name, module in model.named_modules():
        if isinstance(module, MPOLinear):
            entries.append({"name": name, **module.compression_stats()})
    return entries


def convert_mpo_to_dense(model: nn.Module) -> int:
    """Materialise MPO layers back to dense ``nn.Linear`` for universal export.

    Returns the number of converted layers. This is an explicit export step; the
    forward path itself never calls ``reconstruct_weight``.
    """
    converted = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, MPOLinear):
            continue
        dense = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=module.cores[0].device,
            dtype=module.cores[0].dtype,
        )
        with torch.no_grad():
            dense.weight.copy_(module.reconstruct_weight())
            if module.bias is not None and dense.bias is not None:
                dense.bias.copy_(module.bias)
        _set_module(model, name, dense)
        converted += 1
    return converted


def plan_entry_for(plan: RankPlan, name: str) -> LayerPlan | None:
    for entry in plan.entries:
        if entry.name == name:
            return entry
    return None


__all__ = [
    "SurgeryReport",
    "compress_model",
    "convert_mpo_to_dense",
    "mpo_inventory",
    "plan_entry_for",
]
