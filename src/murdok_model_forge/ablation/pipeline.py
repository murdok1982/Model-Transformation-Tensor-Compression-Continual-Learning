"""End-to-end ablation analysis and candidate construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ..core.hashing import hash_payload
from ..models.adapters import ModelBlueprint, discover_projections
from ..models.loader import LoadedModel
from .capture import collect_activations, mean_activation_rms
from .direction import DirectionResult, estimate_directions
from .plan import AblationOutcome, AblationPlan, apply_ablation, build_plan, clone_candidate
from .profiles import AblationProfile


@dataclass
class AblationAnalysis:
    blueprint: ModelBlueprint
    directions: DirectionResult
    plan: AblationPlan
    capture_layers: tuple[int, ...]
    activation_rms: dict[int, float]
    prompt_digest: str
    warnings: list[str] = field(default_factory=list)

    def to_public(self) -> dict[str, Any]:
        return {
            "blueprint": self.blueprint.to_dict(),
            "directions": self.directions.to_dict(),
            "plan": self.plan.to_dict(),
            "capture_layers": list(self.capture_layers),
            "activation_rms": {str(key): value for key, value in self.activation_rms.items()},
            "prompt_digest": self.prompt_digest,
            "warnings": self.warnings,
        }


def _capture_layers(blueprint: ModelBlueprint, profile: AblationProfile) -> list[int]:
    if profile.layers:
        return [layer for layer in profile.layers if 0 <= layer < blueprint.num_layers]
    start = max(0, int(blueprint.num_layers * profile.layer_start) - 1)
    end = min(blueprint.num_layers, int(blueprint.num_layers * profile.layer_end) + 1)
    if end <= start:
        start = 0
        end = blueprint.num_layers
    return list(range(start, end))


def analyze(
    loaded: LoadedModel,
    positive_prompts: list[str],
    negative_prompts: list[str],
    profile: AblationProfile,
    *,
    pooling: str = "last_token",
    max_length: int = 128,
    batch_size: int = 4,
) -> AblationAnalysis:
    if len(positive_prompts) < 2 or len(negative_prompts) < 2:
        from ..core.errors import ValidationError

        raise ValidationError("At least two prompts per class are required for direction estimation.")
    blueprint = discover_projections(loaded.model)
    layers = _capture_layers(blueprint, profile)
    positive = collect_activations(
        loaded.model,
        loaded.tokenizer,
        positive_prompts,
        layers,
        max_length=max_length,
        batch_size=batch_size,
        pooling=pooling,
    )
    negative = collect_activations(
        loaded.model,
        loaded.tokenizer,
        negative_prompts,
        layers,
        max_length=max_length,
        batch_size=batch_size,
        pooling=pooling,
    )
    directions = estimate_directions(
        positive,
        negative,
        eval_fraction=profile.eval_fraction,
        seed=42,
    )
    plan = build_plan(loaded.model, blueprint, directions, profile)
    rms = {**mean_activation_rms(positive), **mean_activation_rms(negative)}
    digest = hash_payload(
        {"positive": positive_prompts, "negative": negative_prompts}
    )
    return AblationAnalysis(
        blueprint=blueprint,
        directions=directions,
        plan=plan,
        capture_layers=tuple(layers),
        activation_rms={key: round(value, 6) for key, value in rms.items()},
        prompt_digest=digest,
        warnings=list(directions.warnings),
    )


def apply_to_candidate(loaded: LoadedModel, analysis: AblationAnalysis) -> tuple[nn.Module, AblationOutcome]:
    """Return an independent candidate with the planned transformations applied."""
    candidate = clone_candidate(loaded.model)
    outcome = apply_ablation(candidate, analysis.plan, analysis.directions)
    return candidate, outcome


def measure_weight_drift(
    reference: nn.Module,
    candidate: nn.Module,
) -> dict[str, float]:
    total_delta = 0.0
    total_norm = 0.0
    modules = 0
    candidate_params = dict(candidate.named_parameters())
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            other = candidate_params.get(name)
            if other is None or other.shape != parameter.shape:
                continue
            delta = (other.detach().float() - parameter.detach().float()).norm().item()
            norm = parameter.detach().float().norm().item()
            total_delta += delta
            total_norm += norm
            modules += 1
    return {
        "parameter_names_compared": float(modules),
        "aggregate_delta_norm": total_delta,
        "aggregate_reference_norm": total_norm,
        "relative_drift": total_delta / total_norm if total_norm > 0 else 0.0,
    }


__all__ = [
    "AblationAnalysis",
    "analyze",
    "apply_to_candidate",
    "measure_weight_drift",
]
