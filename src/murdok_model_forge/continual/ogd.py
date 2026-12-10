"""Orthogonal Gradient Descent: project weight deltas out of protected subspaces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.errors import NumericalError


def activation_basis(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    target_names: Sequence[str],
    *,
    rank: int = 4,
    max_length: int = 96,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Top-``rank`` right singular vectors of the input activations per layer.

    Returned matrices are ``[in_features, k]`` on CPU with orthonormal columns.
    """
    if rank < 1:
        raise NumericalError("OGD rank must be >= 1.")
    device = device or next(model.parameters()).device
    modules = dict(model.named_modules())
    captures: dict[str, list[torch.Tensor]] = {name: [] for name in target_names if name in modules}
    handles = []
    for name in captures:
        module = modules[name]
        if not isinstance(module, nn.Linear):
            continue

        def hook(
            _module: nn.Module,
            inputs: tuple[Any, ...],
            _output: Any,
            *,
            key: str = name,
        ) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                tensor = inputs[0].detach()
                captures[key].append(tensor.reshape(-1, tensor.shape[-1]).float().cpu())

        handles.append(module.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            for text in texts:
                encoded = tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=max_length
                )
                model(
                    input_ids=encoded["input_ids"].to(device),
                    attention_mask=encoded["attention_mask"].to(device),
                )
    finally:
        for handle in handles:
            handle.remove()

    basis: dict[str, torch.Tensor] = {}
    for name, chunks in captures.items():
        if not chunks:
            continue
        matrix = torch.cat(chunks, dim=0)
        if matrix.shape[0] < 2:
            continue
        effective_rank = min(rank, matrix.shape[0], matrix.shape[1])
        _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
        basis[name] = vh[:effective_rank].T.contiguous()
    return basis


def project_delta(delta: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Remove the component of ``delta`` that acts on ``span(basis)``.

    ``delta`` is ``[out, in]`` and ``basis`` is ``[in, k]``. The result satisfies
    ``delta_projected @ basis ≈ 0``.
    """
    if delta.dim() != 2:
        raise NumericalError("OGD projection requires a 2-D delta.")
    if basis.dim() != 2 or basis.shape[0] != delta.shape[1]:
        raise NumericalError("OGD basis shape does not match the delta input dimension.")
    projected = delta - (delta @ basis) @ basis.T
    return projected


def project_deltas(
    deltas: dict[str, torch.Tensor],
    bases: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    projected: dict[str, torch.Tensor] = {}
    removed: dict[str, float] = {}
    for name, delta in deltas.items():
        basis = bases.get(name)
        if basis is None:
            projected[name] = delta
            removed[name] = 0.0
            continue
        new_delta = project_delta(delta.float(), basis.float())
        denominator = float(delta.norm().item())
        removed[name] = (
            float((delta.float() - new_delta).norm().item()) / denominator if denominator > 0 else 0.0
        )
        projected[name] = new_delta.to(delta.dtype)
    return projected, removed


def subspace_residual(delta: torch.Tensor, basis: torch.Tensor) -> float:
    if delta.numel() == 0:
        return 0.0
    return float((delta.float() @ basis.float()).norm().item())


__all__ = [
    "activation_basis",
    "project_delta",
    "project_deltas",
    "subspace_residual",
]
