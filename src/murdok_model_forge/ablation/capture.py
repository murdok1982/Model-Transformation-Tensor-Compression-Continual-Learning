"""Activation capture with guaranteed hook removal."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn

from ..core.errors import ValidationError


def _hidden_from_output(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    if isinstance(output, dict):
        candidate = output.get("last_hidden_state")
        if isinstance(candidate, torch.Tensor):
            return candidate
    candidate = getattr(output, "last_hidden_state", None)
    if isinstance(candidate, torch.Tensor):
        return candidate
    raise TypeError(f"Unsupported block output type: {type(output)!r}")


def last_token_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.dim() != 2:
        raise ValidationError("attention_mask must be [batch, seq].")
    if torch.any(attention_mask.sum(dim=1) == 0):
        raise ValidationError("Every sequence must contain at least one non-pad token.")
    flipped = attention_mask.flip(dims=[1])
    return attention_mask.shape[1] - 1 - flipped.to(torch.int64).argmax(dim=1)


class LastTokenActivationCollector:
    """Capture per-layer hidden states at the last (or mean-pooled) token.

    The reduction happens inside the hook, so all ``[batch, seq, hidden]``
    tensors are never retained at once.
    """

    def __init__(
        self,
        blocks: Iterable[nn.Module],
        layer_indices: Iterable[int],
        *,
        pooling: str = "last_token",
    ) -> None:
        self.blocks = tuple(blocks)
        self.layer_indices = tuple(layer_indices)
        if pooling not in ("last_token", "mean"):
            raise ValidationError(f"Unsupported pooling mode: {pooling}")
        self.pooling = pooling
        self._captured: dict[int, list[torch.Tensor]] = {index: [] for index in self.layer_indices}
        self._attention_mask: torch.Tensor | None = None
        self._handles: list[Any] = []
        for index in self.layer_indices:
            if not 0 <= index < len(self.blocks):
                raise ValidationError(f"Layer index out of range: {index}")
            self._handles.append(self.blocks[index].register_forward_hook(self._make_hook(index)))

    def _make_hook(
        self, layer: int
    ) -> Callable[[nn.Module, tuple[object, ...], object], None]:
        def hook(module: nn.Module, inputs: tuple[object, ...], output: object) -> None:
            hidden = _hidden_from_output(output)
            if hidden.dim() != 3:
                raise ValidationError(f"Layer {layer} hidden state must be 3-D.")
            if self._attention_mask is None:
                raise RuntimeError("prepare() must be called before forward().")
            mask = self._attention_mask
            if mask.shape[0] != hidden.shape[0] or mask.shape[1] != hidden.shape[1]:
                raise ValidationError("Attention mask does not match the hidden states.")
            selected = self._reduce(hidden, mask.to(hidden.device))
            self._captured[layer].append(selected.detach().to("cpu", dtype=torch.float32))

        return hook

    def _reduce(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "last_token":
            indices = last_token_indices(mask).to(hidden.device)
            batch = torch.arange(hidden.shape[0], device=hidden.device)
            return hidden[batch, indices, :]
        weights = mask.to(hidden.dtype).unsqueeze(-1)
        total = weights.sum(dim=1).clamp(min=1.0)
        return (hidden * weights).sum(dim=1) / total

    def prepare(self, attention_mask: torch.Tensor) -> None:
        self._attention_mask = attention_mask.detach()

    def pop(self) -> dict[int, torch.Tensor]:
        result: dict[int, torch.Tensor] = {}
        for layer, chunks in self._captured.items():
            if chunks:
                result[layer] = torch.cat(chunks, dim=0)
            chunks.clear()
        self._attention_mask = None
        return result

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._captured.clear()
        self._attention_mask = None

    @property
    def active_handles(self) -> int:
        return len(self._handles)

    def __enter__(self) -> LastTokenActivationCollector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def collect_activations(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    layer_indices: list[int],
    *,
    max_length: int = 128,
    batch_size: int = 4,
    pooling: str = "last_token",
) -> dict[int, torch.Tensor]:
    """Run the model over prompts and capture reduced activations."""
    if not prompts:
        raise ValidationError("At least one prompt is required.")
    blocks = _decoder_blocks(model)
    collector = LastTokenActivationCollector(blocks, layer_indices, pooling=pooling)
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = encoded["input_ids"].to(device)
                mask = encoded["attention_mask"].to(device)
                collector.prepare(mask)
                model(input_ids=input_ids, attention_mask=mask)
        return collector.pop()
    finally:
        collector.close()


def _decoder_blocks(model: nn.Module) -> tuple[nn.Module, ...]:
    for path in (
        "model.layers",
        "transformer.h",
        "model.decoder.layers",
        "gpt_neox.layers",
        "model.language_model.layers",
        "language_model.model.layers",
    ):
        current: Any = model
        for part in path.split("."):
            current = getattr(current, part, None)
            if current is None:
                break
        if isinstance(current, nn.ModuleList) and len(current) > 0:
            return tuple(current)
    raise ValidationError("Could not locate decoder blocks for activation capture.")


def mean_activation_rms(activations: dict[int, torch.Tensor]) -> dict[int, float]:
    return {
        layer: float(tensor.float().pow(2).mean().sqrt().item())
        for layer, tensor in activations.items()
    }


__all__ = [
    "LastTokenActivationCollector",
    "collect_activations",
    "last_token_indices",
    "mean_activation_rms",
]
