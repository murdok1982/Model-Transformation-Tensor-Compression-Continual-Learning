"""Diagonal empirical Fisher information for EWC."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.errors import NumericalError


def _loss_for_batch(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=mask)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    valid = mask[:, 1:].bool()
    if valid.sum() == 0:
        return logits.sum() * 0.0
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    return loss[valid].mean()


@torch.enable_grad()
def fisher_diagonal(
    model: nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    parameters: list[tuple[str, nn.Parameter]] | None = None,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Empirical Fisher diagonal ``E[(d log p / d theta)^2]``.

    Only the supplied parameters are differentiated. Returns detached CPU
    tensors so the result can be stored with safetensors.
    """
    if not batches:
        raise NumericalError("Fisher estimation requires at least one batch.")
    device = device or next(model.parameters()).device
    named = parameters or [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not named:
        raise NumericalError("No trainable parameters were supplied for Fisher estimation.")
    accumulation = {name: torch.zeros_like(parameter, device="cpu") for name, parameter in named}
    model.eval()
    count = 0
    for batch in batches:
        parameter_list = [parameter for _, parameter in named]
        grads = torch.autograd.grad(
            _loss_for_batch(model, batch, device),
            parameter_list,
            allow_unused=True,
            retain_graph=False,
        )
        for (name, _), grad in zip(named, grads, strict=True):
            if grad is None:
                continue
            accumulation[name] += grad.detach().float().pow(2).cpu()
        count += 1
    if count == 0:
        raise NumericalError("No gradients were produced during Fisher estimation.")
    return {name: value / count for name, value in accumulation.items()}


def update_fisher(
    previous: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    *,
    decay: float = 0.9,
) -> dict[str, torch.Tensor]:
    if not 0.0 <= decay < 1.0:
        raise NumericalError("Fisher decay must be in [0, 1).")
    if not previous:
        return {name: tensor.clone() for name, tensor in current.items()}
    updated: dict[str, torch.Tensor] = {}
    for name, tensor in current.items():
        old = previous.get(name)
        updated[name] = tensor.clone() if old is None else decay * old + (1.0 - decay) * tensor
    return updated


def save_fisher(fisher: dict[str, torch.Tensor], path: Any) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in fisher.items()}, str(path))


def load_fisher(path: Any) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))


def fisher_summary(fisher: dict[str, torch.Tensor]) -> dict[str, float]:
    if not fisher:
        return {"tensors": 0.0, "mean": 0.0, "max": 0.0, "nonzero_fraction": 0.0}
    total = 0.0
    maximum = 0.0
    nonzero = 0
    elements = 0
    for tensor in fisher.values():
        total += float(tensor.double().sum().item())
        maximum = max(maximum, float(tensor.max().item()))
        nonzero += int((tensor != 0).sum().item())
        elements += int(tensor.numel())
    return {
        "tensors": float(len(fisher)),
        "mean": total / elements if elements else 0.0,
        "max": maximum,
        "nonzero_fraction": nonzero / elements if elements else 0.0,
    }


__all__ = [
    "fisher_diagonal",
    "fisher_summary",
    "load_fisher",
    "save_fisher",
    "update_fisher",
]
