"""Elastic Weight Consolidation penalty (diagonal Fisher approximation)."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn

from ..core.errors import NumericalError


def ewc_penalty(
    parameters: Mapping[str, torch.Tensor],
    anchor_values: Mapping[str, torch.Tensor],
    fisher: Mapping[str, torch.Tensor],
    *,
    lam: float = 10.0,
) -> torch.Tensor:
    """``(lam / 2) * sum F_i (theta_i - theta*_i)^2``."""
    if lam < 0:
        raise NumericalError("EWC lambda must be >= 0.")
    if not fisher:
        return torch.tensor(0.0)
    total: torch.Tensor | None = None
    for name, importance in fisher.items():
        parameter = parameters.get(name)
        anchor = anchor_values.get(name)
        if parameter is None or anchor is None:
            continue
        weight = importance.to(parameter.device, dtype=torch.float32)
        delta = (parameter.float() - anchor.float()).pow(2)
        term = (weight * delta).sum()
        total = term if total is None else total + term
    if total is None:
        return torch.tensor(0.0)
    return 0.5 * lam * total


def parameter_snapshot(parameters: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in parameters.items()}


def ewc_from_modules(
    adapter: nn.Module,
    fisher: dict[str, torch.Tensor],
    *,
    lam: float = 10.0,
) -> torch.Tensor:
    parameters = {
        name: parameter
        for name, parameter in adapter.named_parameters()
        if parameter.requires_grad
    }
    anchors = {name: torch.zeros_like(parameter) for name, parameter in parameters.items()}
    return ewc_penalty(parameters, anchors, fisher, lam=lam)


__all__ = ["ewc_from_modules", "ewc_penalty", "parameter_snapshot"]
