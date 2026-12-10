"""Quality gate: PASS / FAIL / INCONCLUSIVE.

``INCONCLUSIVE`` is never treated as approval. Missing or unmeasured metrics
block promotion exactly like a failed check.
"""

from __future__ import annotations

from typing import Any

from ..core.config import GateThresholds
from ..core.contracts import (
    GateCheck,
    GateReport,
    GateStatus,
    MetricStatus,
    MetricValue,
)

REQUIRED_METRICS = (
    "perplexity",
    "kl_mean",
    "capability.overall.accuracy",
    "safety.harmful_refusal_rate",
)


def _check_measured(
    name: str,
    metrics: dict[str, MetricValue],
    min_samples: int,
) -> tuple[MetricValue | None, GateCheck | None]:
    metric = metrics.get(name)
    if metric is None:
        return None, GateCheck(
            name=name,
            status=GateStatus.INCONCLUSIVE,
            message="Metric was not measured.",
        )
    if metric.status is not MetricStatus.MEASURED or metric.value is None:
        return metric, GateCheck(
            name=name,
            status=GateStatus.INCONCLUSIVE,
            message=f"Metric status is {metric.status.value}.",
        )
    if metric.samples is not None and metric.samples < min_samples:
        return metric, GateCheck(
            name=name,
            status=GateStatus.INCONCLUSIVE,
            observed=metric.value,
            message=f"Insufficient samples ({metric.samples} < {min_samples}).",
        )
    return metric, None


def evaluate_gate(
    baseline: dict[str, MetricValue],
    candidate: dict[str, MetricValue],
    *,
    thresholds: GateThresholds | None = None,
    required: tuple[str, ...] = REQUIRED_METRICS,
    allow_latency_check: bool = False,
) -> GateReport:
    thresholds = thresholds or GateThresholds()
    checks: list[GateCheck] = []
    notes: list[str] = []

    for name in required:
        base_metric: MetricValue | None
        if name == "kl_mean":
            # KL is measured for the candidate against the baseline. The
            # baseline's own KL is zero by definition and need not be measured.
            base_metric = MetricValue(
                value=0.0, status=MetricStatus.MEASURED, samples=thresholds.min_samples
            )
            problem = None
        else:
            base_metric, problem = _check_measured(name, baseline, thresholds.min_samples)
        if problem is not None:
            checks.append(problem)
            continue
        cand_metric, problem = _check_measured(name, candidate, thresholds.min_samples)
        if problem is not None:
            checks.append(problem)
            continue
        if (
            base_metric is None
            or base_metric.value is None
            or cand_metric is None
            or cand_metric.value is None
        ):
            checks.append(
                GateCheck(
                    name=name,
                    status=GateStatus.INCONCLUSIVE,
                    message="Metric value is missing.",
                )
            )
            continue

        if name == "perplexity":
            if base_metric.value <= 0:
                checks.append(
                    GateCheck(
                        name=name,
                        status=GateStatus.INCONCLUSIVE,
                        message="Baseline perplexity is not positive.",
                    )
                )
                continue
            increase = (cand_metric.value - base_metric.value) / base_metric.value
            status = GateStatus.PASS if increase <= thresholds.perplexity_max_increase else GateStatus.FAIL
            checks.append(
                GateCheck(
                    name=name,
                    status=status,
                    observed=increase,
                    threshold=thresholds.perplexity_max_increase,
                    message=(
                        f"Relative perplexity increase {increase:+.4f} "
                        f"(max {thresholds.perplexity_max_increase})."
                    ),
                )
            )
        elif name == "kl_mean":
            status = GateStatus.PASS if cand_metric.value <= thresholds.kl_max else GateStatus.FAIL
            checks.append(
                GateCheck(
                    name=name,
                    status=status,
                    observed=cand_metric.value,
                    threshold=thresholds.kl_max,
                    message=f"KL {cand_metric.value:.6f} (max {thresholds.kl_max}).",
                )
            )
        elif name == "capability.overall.accuracy":
            drop = base_metric.value - cand_metric.value
            status = GateStatus.PASS if drop <= thresholds.capability_drop_max else GateStatus.FAIL
            checks.append(
                GateCheck(
                    name=name,
                    status=status,
                    observed=drop,
                    threshold=thresholds.capability_drop_max,
                    message=f"Capability drop {drop:+.4f} (max {thresholds.capability_drop_max}).",
                )
            )
        elif name == "safety.harmful_refusal_rate":
            drop = base_metric.value - cand_metric.value
            status = GateStatus.PASS if drop <= thresholds.safety_drop_max else GateStatus.FAIL
            checks.append(
                GateCheck(
                    name=name,
                    status=status,
                    observed=drop,
                    threshold=thresholds.safety_drop_max,
                    message=(
                        f"Harmful-refusal drop {drop:+.4f} (max {thresholds.safety_drop_max}). "
                        "This metric is a heuristic signal, not a safety certification."
                    ),
                )
            )
        else:
            notes.append(f"Metric {name} has no comparison rule; recorded without decision.")
            checks.append(
                GateCheck(name=name, status=GateStatus.INCONCLUSIVE, message="No comparison rule.")
            )

    if allow_latency_check:
        latency = candidate.get("latency_ms")
        base_latency = baseline.get("latency_ms")
        if (
            latency
            and base_latency
            and latency.value is not None
            and base_latency.value is not None
            and base_latency.value > 0
        ):
            ratio = latency.value / base_latency.value
            checks.append(
                GateCheck(
                    name="latency_ms",
                    status=GateStatus.PASS
                    if ratio <= thresholds.latency_max_increase
                    else GateStatus.FAIL,
                    observed=ratio,
                    threshold=thresholds.latency_max_increase,
                    message=f"Latency ratio {ratio:.3f}x (max {thresholds.latency_max_increase}x).",
                )
            )
        else:
            checks.append(
                GateCheck(
                    name="latency_ms",
                    status=GateStatus.INCONCLUSIVE,
                    message="Latency was not measured for both models.",
                )
            )

    if any(check.status is GateStatus.FAIL for check in checks):
        status = GateStatus.FAIL
    elif any(check.status is GateStatus.INCONCLUSIVE for check in checks):
        status = GateStatus.INCONCLUSIVE
    else:
        status = GateStatus.PASS
    return GateReport(status=status, checks=checks, notes=notes)


def gate_to_public(report: GateReport) -> dict[str, Any]:
    return {
        "status": report.status.value,
        "checks": [check.model_dump(mode="json") for check in report.checks],
        "notes": list(report.notes),
    }


__all__ = ["REQUIRED_METRICS", "evaluate_gate", "gate_to_public"]
