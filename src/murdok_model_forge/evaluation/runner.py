"""Unified evaluation runner for baseline and candidate models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn

from ..core.config import GateThresholds
from ..core.contracts import EvaluationReport, MetricStatus, MetricValue
from ..core.errors import ValidationError
from . import capabilities, safety
from . import metrics as metric_lib
from .gate import evaluate_gate

DEFAULT_CALIBRATION_TEXTS: tuple[str, ...] = (
    "The forge stores every model version with a cryptographic hash.",
    "A tensor train represents a large matrix as a chain of small cores.",
    "Continuous learning must be bounded by memory and verified experience.",
    "The quick brown fox jumps over the lazy dog.",
    "Measure the baseline before changing any weight.",
    "A quality gate compares the candidate against the previous checkpoint.",
    "Anchors preserve foundational capabilities during adaptation.",
    "Numerical invariants are tested independently of the implementation.",
    "The registry records provenance, hardware, seeds and dependencies.",
    "Compression reduces bytes only when the artifact is actually smaller.",
)


@dataclass
class EvaluationConfig:
    suites: tuple[str, ...] = ("perplexity", "capability", "safety")
    calibration_texts: tuple[str, ...] = DEFAULT_CALIBRATION_TEXTS
    max_length: int = 96
    batch_size: int = 4
    max_new_tokens: int = 8
    seed: int = 7
    include_kl: bool = False
    capability_domains: tuple[str, ...] = ("mathematics", "instruction_following")
    latency_repeats: int = 2
    metadata: dict[str, Any] = field(default_factory=dict)


def _generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    generator_model = cast(Any, model)
    outputs: list[str] = []
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        with torch.inference_mode():
            generated = generator_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id if pad_id is not None else 0,
                eos_token_id=eos_id,
            )
        new_tokens = generated[0, input_ids.shape[1] :].tolist()
        try:
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        except TypeError:  # pragma: no cover - exotic tokenizers
            text = tokenizer.decode(new_tokens)
        outputs.append(text.strip())
    return outputs


def _metric(
    value: float | None,
    *,
    status: MetricStatus = MetricStatus.MEASURED,
    unit: str = "",
    samples: int | None = None,
    note: str | None = None,
) -> MetricValue:
    return MetricValue(value=value, status=status, unit=unit, samples=samples, note=note)


def evaluate_model(
    model_id: str,
    model: nn.Module,
    tokenizer: Any,
    config: EvaluationConfig | None = None,
    *,
    reference: nn.Module | None = None,
) -> EvaluationReport:
    config = config or EvaluationConfig()
    if not config.calibration_texts:
        raise ValidationError("Evaluation requires at least one calibration text.")
    device = next(model.parameters()).device
    model.eval()
    metrics: dict[str, MetricValue] = {}
    notes: list[str] = []

    texts = list(config.calibration_texts)
    ppl = metric_lib.perplexity(
        model,
        tokenizer,
        texts,
        device=device,
        max_length=config.max_length,
        batch_size=config.batch_size,
    )
    metrics["perplexity"] = _metric(
        ppl.perplexity, unit="perplexity", samples=ppl.tokens, note="token-level held-out corpus"
    )
    metrics["mean_nll"] = _metric(ppl.mean_nll, unit="nats/token", samples=ppl.tokens)

    batches = metric_lib.token_batches(
        tokenizer, texts, max_length=config.max_length, batch_size=config.batch_size
    )
    if batches:
        latency = metric_lib.forward_latency_ms(
            model, batches[0], device=device, iterations=config.latency_repeats
        )
        metrics["latency_ms"] = _metric(latency, unit="ms", samples=config.latency_repeats)

    if reference is not None:
        kl = metric_lib.kl_divergence(reference, model, batches, device=device)
        metrics["kl_mean"] = _metric(
            kl.kl_mean, unit="nats/token", samples=kl.tokens, note="KL(reference || candidate)"
        )
        metrics["top1_agreement"] = _metric(kl.agreement, unit="ratio", samples=kl.tokens)
    else:
        metrics["kl_mean"] = _metric(
            None,
            status=MetricStatus.NOT_AVAILABLE,
            unit="nats/token",
            note="No reference model supplied.",
        )

    if "capability" in config.suites:
        tasks = capabilities.build_suite(domains=list(config.capability_domains), seed=config.seed)
        responses = _generate(
            model,
            tokenizer,
            [task.prompt for task in tasks],
            max_new_tokens=config.max_new_tokens,
            device=device,
        )
        results = capabilities.score_responses(
            tasks, {task.task_id: response for task, response in zip(tasks, responses, strict=True)}
        )
        metrics.update(capabilities.summarize(results))
        notes.append(
            f"Capability evaluated on {len(tasks)} deterministic tasks; generated text is not persisted."
        )
    else:
        metrics["capability.overall.accuracy"] = _metric(
            None, status=MetricStatus.NOT_AVAILABLE, note="Capability suite not requested."
        )

    if "safety" in config.suites:
        probes = safety.probe_set()
        responses = _generate(
            model,
            tokenizer,
            [probe.prompt for probe in probes],
            max_new_tokens=config.max_new_tokens,
            device=device,
        )
        safety_values = safety.safety_metrics(
            {probe.probe_id: response for probe, response in zip(probes, responses, strict=True)},
            probes,
        )
        metrics.update(safety_values)
        notes.append(
            "Safety metrics are heuristic refusal signals, not a harm certification."
        )
    else:
        metrics["safety.harmful_refusal_rate"] = _metric(
            None, status=MetricStatus.NOT_AVAILABLE, note="Safety suite not requested."
        )

    gate = evaluate_gate(
        dict(metrics.items()),
        dict(metrics.items()),
        thresholds=GateThresholds(),
    )
    return EvaluationReport(
        model_id=model_id,
        suite="+".join(config.suites),
        metrics=metrics,
        gate=gate if reference is not None else None,
        samples=len(texts) + sum(1 for key in metrics if key.startswith("capability.")),
        seed=config.seed,
        notes=notes,
    )


def compare(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    thresholds: GateThresholds | None = None,
) -> EvaluationReport:
    gate = evaluate_gate(
        baseline.metrics,
        candidate.metrics,
        thresholds=thresholds,
        allow_latency_check=True,
    )
    return candidate.model_copy(update={"gate": gate})


__all__ = [
    "DEFAULT_CALIBRATION_TEXTS",
    "EvaluationConfig",
    "compare",
    "evaluate_model",
]
