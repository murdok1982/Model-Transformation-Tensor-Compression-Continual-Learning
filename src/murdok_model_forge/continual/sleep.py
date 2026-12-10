"""Sleep phase: replay + KL + EWC → trim → Fisher damping → OGD → safe merge."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.contracts import Episode
from ..core.errors import EmptyMemoryError, NumericalError, ValidationError
from .anchors import AnchorExample
from .ewc import ewc_penalty
from .lora import LoRAAdapter, apply_delta, attach_lora
from .ogd import project_deltas

IGNORE_INDEX = -100


@dataclass
class SleepConfig:
    rank: int = 4
    alpha: float = 8.0
    epochs: int = 1
    learning_rate: float = 1e-3
    batch_size: int = 2
    max_samples: int = 32
    max_length: int = 192
    replay_ratio: float = 1.0
    kl_weight: float = 0.5
    ewc_lambda: float = 1.0
    fisher_gamma: float = 10.0
    trim_quantile: float = 0.0
    merge_eta: float = 0.5
    ogd_rank: int = 2
    max_steps: int = 40
    seed: int = 42
    max_layers: int = 8

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValidationError("LoRA rank must be >= 1.")
        if not 0.0 <= self.trim_quantile < 1.0:
            raise ValidationError("trim_quantile must be in [0, 1).")
        if not 0.0 <= self.merge_eta <= 1.0:
            raise ValidationError("merge_eta must be in [0, 1].")
        if self.epochs < 1:
            raise ValidationError("epochs must be >= 1.")


@dataclass
class SleepReport:
    trained: bool
    steps: int
    epochs: int
    loss_start: float
    loss_end: float
    replay_samples: int
    episode_samples: int
    adapter_parameters: int
    target_layers: list[str] = field(default_factory=list)
    delta_norms: dict[str, float] = field(default_factory=dict)
    trimmed_fraction: float = 0.0
    ogd_removed: dict[str, float] = field(default_factory=dict)
    ewc_final: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trained": self.trained,
            "steps": self.steps,
            "epochs": self.epochs,
            "loss_start": self.loss_start,
            "loss_end": self.loss_end,
            "replay_samples": self.replay_samples,
            "episode_samples": self.episode_samples,
            "adapter_parameters": self.adapter_parameters,
            "target_layers": list(self.target_layers),
            "delta_norms": self.delta_norms,
            "trimmed_fraction": self.trimmed_fraction,
            "ogd_removed": self.ogd_removed,
            "ewc_final": self.ewc_final,
            "notes": list(self.notes),
        }


@dataclass
class SleepOutcome:
    candidate: nn.Module
    adapter: LoRAAdapter
    report: SleepReport

    def to_public(self) -> dict[str, Any]:
        return {
            "report": self.report.to_dict(),
            "candidate_parameters": sum(parameter.numel() for parameter in self.candidate.parameters()),
        }


def _encode(tokenizer: Any, text: str, max_length: int) -> dict[str, list[int]]:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    ids = list(encoded["input_ids"])
    mask = list(encoded.get("attention_mask", [1] * len(ids)))
    return {"input_ids": ids, "attention_mask": mask}


def _collate(
    samples: list[dict[str, list[int]]],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    width = max(len(sample["input_ids"]) for sample in samples)
    input_ids = []
    masks = []
    labels = []
    for sample in samples:
        ids = sample["input_ids"]
        mask = sample["attention_mask"]
        padding = width - len(ids)
        input_ids.append(ids + [pad_id] * padding)
        masks.append(mask + [0] * padding)
        labels.append(ids + [IGNORE_INDEX] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _shifted_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits[:, :-1, :].float()
    targets = labels[:, 1:]
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def _kl_to_reference(
    reference: nn.Module,
    student_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    with torch.no_grad():
        teacher = reference(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits[:, :-1, :].float()
    student = student_logits[:, :-1, :].float()
    teacher_log_probs = F.log_softmax(teacher, dim=-1)
    student_log_probs = F.log_softmax(student, dim=-1)
    mask = batch["attention_mask"][:, 1:].to(device).bool()
    if mask.sum() == 0:
        return torch.tensor(0.0, device=device)
    kl = (teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    return kl[mask].mean()


def _gather_training_texts(
    episodes: Sequence[Episode],
    anchors: Sequence[AnchorExample],
    config: SleepConfig,
) -> tuple[list[str], list[str]]:
    episode_texts: list[str] = []
    for episode in episodes:
        if not episode.verified or not episode.candidates:
            continue
        best_index = max(range(len(episode.candidates)), key=lambda index: episode.rewards[index])
        if episode.rewards[best_index] <= 0:
            continue
        prompt = str(episode.task.get("prompt", ""))
        episode_texts.append(f"{prompt}\n{episode.candidates[best_index]}".strip())
    anchor_texts = [f"{anchor.prompt}\n{anchor.reference}".strip() for anchor in anchors]
    if not episode_texts:
        raise EmptyMemoryError(
            "No verified successful experiences are available for sleep.",
            hint="Run the wake phase and verify candidates first.",
        )
    episode_texts = episode_texts[: config.max_samples]
    replay_count = math.ceil(len(episode_texts) * config.replay_ratio)
    replay = anchor_texts[: max(1, min(replay_count, config.max_samples))] if anchor_texts else []
    return episode_texts, replay


def train_adapter(
    base_model: nn.Module,
    tokenizer: Any,
    episodes: Sequence[Episode],
    anchors: Sequence[AnchorExample],
    *,
    config: SleepConfig | None = None,
    fisher: dict[str, torch.Tensor] | None = None,
    progress: Any = None,
) -> tuple[LoRAAdapter, nn.Module, SleepReport]:
    """Train an ephemeral adapter on a private copy of the base model."""
    config = config or SleepConfig()
    episode_texts, replay_texts = _gather_training_texts(episodes, anchors, config)
    if not episode_texts:
        raise EmptyMemoryError("No usable verified episodes were found.")

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    device = next(base_model.parameters()).device
    working = copy.deepcopy(base_model).to(device)
    working.train()
    reference = copy.deepcopy(base_model).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    adapter = attach_lora(
        working,
        rank=config.rank,
        alpha=config.alpha,
        max_layers=config.max_layers,
    )
    trainable = adapter.parameters()
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    texts = episode_texts + replay_texts
    samples = [_encode(tokenizer, text, config.max_length) for text in texts]
    rng = random.Random(config.seed)
    anchor_samples = [
        _encode(tokenizer, text, config.max_length) for text in replay_texts
    ]
    steps = 0
    losses: list[float] = []
    ewc_value = 0.0
    for _epoch in range(config.epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        for start in range(0, len(order), config.batch_size):
            if steps >= config.max_steps:
                break
            batch_samples = [samples[index] for index in order[start : start + config.batch_size]]
            if not batch_samples:
                continue
            batch = _collate(batch_samples, pad_id)
            input_ids = batch["input_ids"].to(device)
            attention = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = working(input_ids=input_ids, attention_mask=attention)
            loss = _shifted_loss(outputs.logits, labels)
            if config.kl_weight > 0 and anchor_samples:
                anchor_batch = _collate(anchor_samples[: config.batch_size], pad_id)
                anchor_inputs = anchor_batch["input_ids"].to(device)
                anchor_attention = anchor_batch["attention_mask"].to(device)
                anchor_logits = working(
                    input_ids=anchor_inputs, attention_mask=anchor_attention
                ).logits
                kl = _kl_to_reference(reference, anchor_logits, anchor_batch, device)
                loss = loss + config.kl_weight * kl
            if fisher:
                parameters: dict[str, torch.Tensor] = dict(adapter.named_parameters())
                anchors_zero = {
                    name: torch.zeros_like(parameter) for name, parameter in parameters.items()
                }
                penalty = ewc_penalty(parameters, anchors_zero, fisher, lam=config.ewc_lambda)
                ewc_value = float(penalty.detach().item())
                loss = loss + penalty
            if not torch.isfinite(loss):
                raise NumericalError("Adapter training produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().item()))
            steps += 1
            if progress is not None:
                progress(min(0.9, 0.1 + 0.8 * steps / max(1, config.max_steps)))
        if steps >= config.max_steps:
            break
    if steps == 0:
        raise ValidationError("No training steps were executed.")

    working.eval()
    report = SleepReport(
        trained=True,
        steps=steps,
        epochs=config.epochs,
        loss_start=losses[0],
        loss_end=losses[-1],
        replay_samples=len(replay_texts),
        episode_samples=len(episode_texts),
        adapter_parameters=adapter.parameter_count(),
        target_layers=list(adapter.targets),
        ewc_final=ewc_value,
        notes=[
            "Base weights were frozen; only adapter parameters were optimized.",
            "Anchors are replayed from the immutable store.",
        ],
    )
    return adapter, working, report


def _fisher_importance(
    fisher: dict[str, torch.Tensor] | None,
    targets: list[str],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not fisher:
        return {name: torch.ones((), device=device) for name in targets}
    importance: dict[str, torch.Tensor] = {}
    for name in targets:
        values = []
        for suffix in ("lora_A", "lora_B"):
            tensor = fisher.get(f"{name}.{suffix}")
            if tensor is not None:
                values.append(float(tensor.mean().item()))
        importance[name] = torch.tensor(sum(values) / len(values) if values else 1.0, device=device)
    return importance


def build_safe_candidate(
    base_model: nn.Module,
    adapter: LoRAAdapter,
    *,
    config: SleepConfig | None = None,
    fisher: dict[str, torch.Tensor] | None = None,
    ogd_bases: dict[str, torch.Tensor] | None = None,
    report: SleepReport | None = None,
) -> SleepOutcome:
    """Compute a bounded delta and merge it into an independent candidate."""
    config = config or SleepConfig()
    deltas = adapter.deltas()
    if not deltas:
        raise NumericalError("Adapter produced no deltas.")
    device = next(base_model.parameters()).device
    importance = _fisher_importance(fisher, list(deltas), device)
    trimmed_total = 0
    element_total = 0
    processed: dict[str, torch.Tensor] = {}
    for name, delta in deltas.items():
        tensor = delta.float()
        if config.trim_quantile > 0:
            threshold = torch.quantile(tensor.abs().flatten(), config.trim_quantile)
            mask = tensor.abs() >= threshold
            trimmed_total += int((~mask).sum().item())
            tensor = torch.where(mask, tensor, torch.zeros_like(tensor))
        element_total += tensor.numel()
        damp = 1.0 / (1.0 + config.fisher_gamma * importance[name].to(tensor.device))
        processed[name] = tensor * damp * config.merge_eta
    trimmed_fraction = trimmed_total / element_total if element_total else 0.0

    ogd_removed: dict[str, float] = {}
    if ogd_bases:
        processed, ogd_removed = project_deltas(processed, ogd_bases)

    candidate = copy.deepcopy(base_model).to(device)
    candidate.eval()
    apply_delta(candidate, processed)
    adapter.zero()
    if report is None:
        report = SleepReport(
            trained=True,
            steps=0,
            epochs=config.epochs,
            loss_start=float("nan"),
            loss_end=float("nan"),
            replay_samples=0,
            episode_samples=0,
            adapter_parameters=adapter.parameter_count(),
            target_layers=list(adapter.targets),
        )
    report.trimmed_fraction = trimmed_fraction
    report.ogd_removed = ogd_removed
    report.delta_norms = {name: float(delta.norm().item()) for name, delta in processed.items()}
    report.notes.append("Adapter reset to zero after delta extraction.")
    return SleepOutcome(candidate=candidate, adapter=adapter, report=report)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "SleepConfig",
    "SleepOutcome",
    "SleepReport",
    "build_safe_candidate",
    "parameter_count",
    "train_adapter",
]
