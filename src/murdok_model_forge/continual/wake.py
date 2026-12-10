"""Wake phase: curriculum → generation → external verification → episodic memory.

Only externally verified trajectories enter memory. The competence-frontier
filter accepts tasks whose group success rate lies in ``[min_success, max_success]``
so that trivial and impossible tasks do not dominate training.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn

from ..core.contracts import Episode, MemorySource
from ..core.errors import ValidationError
from ..core.hashing import hash_payload
from .episodic import EpisodicMemory
from .verifier import Verification, VerifierRegistry, VerifierTask

GenerateFn = Callable[[list[str], int], list[str]]


@dataclass
class WakeConfig:
    group_size: int = 4
    min_success: float = 0.15
    max_success: float = 0.85
    temperature: float = 0.9
    top_p: float = 0.95
    max_new_tokens: int = 16
    max_length: int = 256
    seed: int = 42
    store_failures: bool = False
    max_tasks: int = 32

    def __post_init__(self) -> None:
        if self.group_size < 1:
            raise ValidationError("group_size must be >= 1.")
        if not 0.0 <= self.min_success < self.max_success <= 1.0:
            raise ValidationError("Invalid competence frontier bounds.")


@dataclass
class WakeTaskReport:
    task_id: str
    domain: str
    success_rate: float
    frontier: bool
    stored: bool
    verifications: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "success_rate": self.success_rate,
            "frontier": self.frontier,
            "stored": self.stored,
            "verifications": self.verifications,
        }


@dataclass
class WakeReport:
    tasks_processed: int
    tasks_in_frontier: int
    candidates_generated: int
    candidates_verified: int
    accepted: int
    episodes_added: int
    duplicates: int
    rejected: int
    details: list[WakeTaskReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks_processed": self.tasks_processed,
            "tasks_in_frontier": self.tasks_in_frontier,
            "candidates_generated": self.candidates_generated,
            "candidates_verified": self.candidates_verified,
            "accepted": self.accepted,
            "episodes_added": self.episodes_added,
            "duplicates": self.duplicates,
            "rejected": self.rejected,
            "details": [detail.to_dict() for detail in self.details],
        }


def _default_generate(
    model: nn.Module,
    tokenizer: Any,
    config: WakeConfig,
) -> GenerateFn:
    def generate(prompts: list[str], group_size: int) -> list[str]:
        generator_model = cast(Any, model)
        device = next(model.parameters()).device
        outputs: list[str] = []
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for prompt in prompts:
            encoded = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=config.max_length
            )
            input_ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            for sample_index in range(group_size):
                torch.manual_seed(config.seed + sample_index)
                with torch.inference_mode():
                    generated = generator_model.generate(
                        input_ids=input_ids,
                        attention_mask=mask,
                        max_new_tokens=config.max_new_tokens,
                        do_sample=group_size > 1,
                        temperature=config.temperature if group_size > 1 else 1.0,
                        top_p=config.top_p,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                new_tokens = generated[0, input_ids.shape[1] :].tolist()
                try:
                    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                except TypeError:  # pragma: no cover
                    text = tokenizer.decode(new_tokens)
                outputs.append(text.strip())
        return outputs

    return generate


def _episode_hash(task: VerifierTask, candidates: list[str]) -> str:
    return hashlib.sha256(
        hash_payload({"task": task.task_id, "prompt": task.prompt, "candidates": candidates}).encode()
    ).hexdigest()


def run_wake(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[VerifierTask],
    memory: EpisodicMemory,
    *,
    config: WakeConfig | None = None,
    verifier: VerifierRegistry | None = None,
    generate_fn: GenerateFn | None = None,
    model_id: str = "unregistered",
) -> WakeReport:
    config = config or WakeConfig()
    verifier = verifier or VerifierRegistry()
    if not tasks:
        raise ValidationError("Wake requires at least one curriculum task.")
    generate_fn = generate_fn or _default_generate(model, tokenizer, config)

    details: list[WakeTaskReport] = []
    generated_total = 0
    verified_total = 0
    accepted_total = 0
    stored_total = 0
    duplicates = 0
    rejected = 0
    frontier_count = 0

    for task in tasks[: config.max_tasks]:
        domain = str(task.metadata.get("domain", "general"))
        candidates = generate_fn([task.prompt], config.group_size)
        generated_total += len(candidates)
        verifications: list[Verification] = []
        for candidate in candidates:
            result = verifier.verify(task, candidate)
            verifications.append(result)
            verified_total += 1
        rewards = [result.score for result in verifications]
        success_rate = sum(rewards) / len(rewards) if rewards else 0.0
        in_frontier = config.min_success <= success_rate <= config.max_success
        passing = [
            candidate
            for candidate, result in zip(candidates, verifications, strict=True)
            if result.passed
        ]
        accepted_total += len(passing)
        stored = False
        if in_frontier and passing:
            frontier_count += 1
            episode = Episode(
                episode_hash=_episode_hash(task, passing),
                task={
                    "task_id": task.task_id,
                    "prompt": task.prompt,
                    "domain": domain,
                    "verifier": task.verifier,
                    "expected": task.expected,
                    "source": "curated_curriculum",
                },
                candidates=passing,
                rewards=rewards,
                domain=domain,
                source=MemorySource.VERIFIED_EXTERNAL,
                success_rate=success_rate,
                verified=True,
            )
            stored = memory.add(episode)
            if stored:
                stored_total += 1
            else:
                duplicates += 1
        elif not in_frontier:
            rejected += 1
        details.append(
            WakeTaskReport(
                task_id=task.task_id,
                domain=domain,
                success_rate=success_rate,
                frontier=in_frontier,
                stored=stored,
                verifications=[result.to_dict() for result in verifications],
            )
        )
    return WakeReport(
        tasks_processed=len(details),
        tasks_in_frontier=frontier_count,
        candidates_generated=generated_total,
        candidates_verified=verified_total,
        accepted=accepted_total,
        episodes_added=stored_total,
        duplicates=duplicates,
        rejected=rejected,
        details=details,
    )


__all__ = ["WakeConfig", "WakeReport", "WakeTaskReport", "run_wake"]
