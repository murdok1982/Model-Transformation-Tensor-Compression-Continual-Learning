"""Ablation planning and candidate transformation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ..core.errors import ValidationError
from ..models.adapters import ModelBlueprint, ProjectionSpec, discover_projections
from .direction import DirectionResult
from .orthogonalize import OrthogonalizationResult, apply_to_module
from .profiles import AblationProfile


@dataclass
class AblationTarget:
    layer: int
    kind: str
    path: str
    module_name: str
    scale: float
    direction_layer: int | None
    has_direction: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "kind": self.kind,
            "path": self.path,
            "module_name": self.module_name,
            "scale": self.scale,
            "direction_layer": self.direction_layer,
            "has_direction": self.has_direction,
        }


@dataclass
class AblationPlan:
    profile: AblationProfile
    targets: list[AblationTarget]
    layers: tuple[int, ...]
    skipped: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.model_dump(),
            "layers": list(self.layers),
            "targets": [target.to_dict() for target in self.targets],
            "skipped": self.skipped,
            "target_count": len(self.targets),
        }


@dataclass
class AblationOutcome:
    applied: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    parameters_changed: int
    max_relative_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "skipped": self.skipped,
            "parameters_changed": self.parameters_changed,
            "max_relative_delta": self.max_relative_delta,
            "applied_count": len(self.applied),
        }


def _modules_by_name(model: nn.Module) -> dict[str, nn.Module]:
    return dict(model.named_modules())


def build_plan(
    model: nn.Module,
    blueprint: ModelBlueprint,
    directions: DirectionResult,
    profile: AblationProfile,
) -> AblationPlan:
    layers = blueprint.select_layers(profile.layer_start, profile.layer_end, profile.layers)
    available_directions = set(directions.directions)
    module_map = _modules_by_name(model)
    targets: list[AblationTarget] = []
    skipped: list[dict[str, Any]] = []

    for layer in layers:
        for spec in blueprint.projections_for_layers((layer,)):
            if spec.kind not in profile.target_kinds:
                continue
            module_name = _module_name_for(model, spec)
            if module_name is None or module_name not in module_map:
                skipped.append(
                    {"layer": layer, "path": spec.path, "reason": "module_not_found"}
                )
                continue
            direction_layer = layer if layer in available_directions else None
            if direction_layer is None:
                direction_layer = _nearest_direction(layer, available_directions)
            targets.append(
                AblationTarget(
                    layer=layer,
                    kind=spec.kind,
                    path=spec.path,
                    module_name=module_name,
                    scale=profile.scale,
                    direction_layer=direction_layer,
                    has_direction=direction_layer is not None,
                )
            )
    if not targets:
        raise ValidationError(
            "No ablation targets were selected.",
            hint="Widen the layer range or the target kinds.",
        )
    return AblationPlan(profile=profile, targets=targets, layers=layers, skipped=skipped)


def _nearest_direction(layer: int, available: set[int]) -> int | None:
    if not available:
        return None
    return min(available, key=lambda candidate: (abs(candidate - layer), candidate))


def _module_name_for(model: nn.Module, spec: ProjectionSpec) -> str | None:
    for name, module in model.named_modules():
        if module is spec.module:
            return name
    return None


def apply_ablation(
    model: nn.Module,
    plan: AblationPlan,
    directions: DirectionResult,
) -> AblationOutcome:
    """Mutate ``model`` (which must be a candidate copy) according to ``plan``."""
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    changed = 0
    max_relative = 0.0
    module_map = _modules_by_name(model)

    for target in plan.targets:
        module = module_map.get(target.module_name)
        if module is None:
            skipped.append({"module": target.module_name, "reason": "module_missing"})
            continue
        if target.direction_layer is None or target.direction_layer not in directions.directions:
            skipped.append({"module": target.module_name, "reason": "no_direction"})
            continue
        direction = directions.directions[target.direction_layer]
        try:
            result: OrthogonalizationResult = apply_to_module(
                module,
                direction,
                scale=target.scale,
                norm_mode=plan.profile.norm_mode,
            )
        except Exception as exc:
            skipped.append(
                {"module": target.module_name, "reason": f"failed:{type(exc).__name__}"}
            )
            continue
        changed += sum(parameter.numel() for parameter in module.parameters())
        max_relative = max(max_relative, result.relative_delta)
        applied.append(
            {
                "layer": target.layer,
                "kind": target.kind,
                "module": target.module_name,
                "direction_layer": target.direction_layer,
                **result.to_dict(),
            }
        )
    return AblationOutcome(
        applied=applied,
        skipped=skipped,
        parameters_changed=changed,
        max_relative_delta=max_relative,
    )


def clone_candidate(model: nn.Module) -> nn.Module:
    """Independent CPU copy; the original object is never touched."""
    candidate = copy.deepcopy(model)
    candidate.eval()
    return candidate


def move_model(model: nn.Module, device: torch.device) -> nn.Module:
    model.to(device)
    model.eval()
    return model


__all__ = [
    "AblationOutcome",
    "AblationPlan",
    "AblationTarget",
    "apply_ablation",
    "build_plan",
    "clone_candidate",
    "discover_projections",
    "move_model",
]
