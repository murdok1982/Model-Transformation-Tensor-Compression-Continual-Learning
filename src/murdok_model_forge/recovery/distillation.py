"""Bounded quality recovery by distillation/calibration.

Training is explicit: steps, learning rate, texts and seed are recorded. The
function reports the measured losses; it never claims recovery without a
post-recovery evaluation.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.errors import NumericalError, ValidationError


@dataclass
class DistillationConfig:
    steps: int = 20
    learning_rate: float = 5e-4
    batch_size: int = 1
    max_length: int = 128
    temperature: float = 1.0
    kl_weight: float = 0.7
    ce_weight: float = 0.3
    seed: int = 42
    trainable: str = "all"  # all | last_linear

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValidationError("Distillation requires at least one step.")
        if not 0.0 <= self.kl_weight <= 1.0:
            raise ValidationError("kl_weight must be in [0, 1].")


@dataclass
class DistillationReport:
    steps: int
    loss_start: float
    loss_end: float
    kl_component: float
    ce_component: float
    trainable_parameters: int
    texts: int
    device: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "loss_start": self.loss_start,
            "loss_end": self.loss_end,
            "kl_component": self.kl_component,
            "ce_component": self.ce_component,
            "trainable_parameters": self.trainable_parameters,
            "texts": self.texts,
            "device": self.device,
            "notes": list(self.notes),
        }


def _batch(
    tokenizer: Any,
    texts: list[str],
    max_length: int,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    ids = encoded["input_ids"].to(torch.long)
    mask = encoded["attention_mask"].to(torch.long)
    labels = ids.clone()
    labels[mask == 0] = -100
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def distill(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    config: DistillationConfig | None = None,
    progress: Any = None,
) -> tuple[nn.Module, DistillationReport]:
    """Train a student copy against a frozen teacher on fixed texts."""
    config = config or DistillationConfig()
    if not texts:
        raise ValidationError("Distillation requires calibration texts.")
    device = next(student.parameters()).device
    working = copy.deepcopy(student).to(device)
    working.train()
    reference = copy.deepcopy(teacher).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    if config.trainable == "last_linear":
        parameters = []
        linear_modules = [module for module in working.modules() if isinstance(module, nn.Linear)]
        if linear_modules:
            parameters = list(linear_modules[-1].parameters())
        for parameter in working.parameters():
            parameter.requires_grad_(False)
        for parameter in parameters:
            parameter.requires_grad_(True)
    else:
        parameters = [parameter for parameter in working.parameters() if parameter.requires_grad]
    if not parameters:
        raise NumericalError("No trainable parameters selected for distillation.")
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    losses: list[float] = []
    kl_value = 0.0
    ce_value = 0.0

    corpus = list(texts)
    steps_done = 0
    for _ in range(config.steps):
        sample = rng.sample(corpus, min(config.batch_size, len(corpus)))
        batch = _batch(tokenizer, sample, config.max_length)
        input_ids = batch["input_ids"].to(device)
        attention = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        student_logits = working(input_ids=input_ids, attention_mask=attention).logits
        ce = F.cross_entropy(
            student_logits[:, :-1, :].float().reshape(-1, student_logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        with torch.no_grad():
            teacher_logits = reference(input_ids=input_ids, attention_mask=attention).logits
        if config.temperature != 1.0:
            student_log_probs = F.log_softmax(student_logits[:, :-1, :] / config.temperature, dim=-1)
            teacher_probs = F.softmax(teacher_logits[:, :-1, :] / config.temperature, dim=-1)
            kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        else:
            student_log_probs = F.log_softmax(student_logits[:, :-1, :].float(), dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits[:, :-1, :].float(), dim=-1)
            kl = F.kl_div(student_log_probs, teacher_log_probs.exp(), reduction="batchmean")
        loss = config.kl_weight * kl + config.ce_weight * ce
        if not torch.isfinite(loss):
            raise NumericalError("Distillation produced a non-finite loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        kl_value = float(kl.detach().item())
        ce_value = float(ce.detach().item())
        steps_done += 1
        if progress is not None:
            progress(steps_done / config.steps)

    working.eval()
    return working, DistillationReport(
        steps=steps_done,
        loss_start=losses[0],
        loss_end=losses[-1],
        kl_component=kl_value,
        ce_component=ce_value,
        trainable_parameters=sum(parameter.numel() for parameter in parameters),
        texts=len(corpus),
        device=str(device),
        notes=[
            "Quality recovery is measured after training; this report is not a quality claim.",
            "Teacher remains frozen and unchanged.",
        ],
    )


__all__ = ["DistillationConfig", "DistillationReport", "distill"]
