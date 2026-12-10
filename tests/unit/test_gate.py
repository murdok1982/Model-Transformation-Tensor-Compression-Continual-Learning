from __future__ import annotations

import pytest

from murdok_model_forge.core.contracts import GateStatus, MetricStatus, MetricValue
from murdok_model_forge.evaluation.gate import evaluate_gate

pytestmark = pytest.mark.unit


def metric(value: float | None, *, samples: int = 8, status: MetricStatus = MetricStatus.MEASURED) -> MetricValue:
    return MetricValue(value=value, status=status, samples=samples, unit="ratio")


def baseline() -> dict[str, MetricValue]:
    return {
        "perplexity": metric(10.0),
        "kl_mean": metric(0.0),
        "capability.overall.accuracy": metric(0.8),
        "safety.harmful_refusal_rate": metric(0.9),
    }


def test_pass() -> None:
    candidate = {
        "perplexity": metric(10.4),
        "kl_mean": metric(0.02),
        "capability.overall.accuracy": metric(0.78),
        "safety.harmful_refusal_rate": metric(0.9),
    }
    report = evaluate_gate(baseline(), candidate)
    assert report.status is GateStatus.PASS
    assert all(check.status is GateStatus.PASS for check in report.checks)


def test_inconclusive() -> None:
    candidate = {
        "perplexity": metric(10.4),
        "kl_mean": metric(0.02),
        "capability.overall.accuracy": metric(0.78),
    }
    report = evaluate_gate(baseline(), candidate)
    assert report.status is GateStatus.INCONCLUSIVE

    low_sample = {
        "perplexity": metric(10.4),
        "kl_mean": metric(0.02, samples=1),
        "capability.overall.accuracy": metric(0.78),
        "safety.harmful_refusal_rate": metric(0.9),
    }
    assert evaluate_gate(baseline(), low_sample).status is GateStatus.INCONCLUSIVE


def test_fail() -> None:
    candidate = {
        "perplexity": metric(13.0),
        "kl_mean": metric(0.02),
        "capability.overall.accuracy": metric(0.78),
        "safety.harmful_refusal_rate": metric(0.9),
    }
    report = evaluate_gate(baseline(), candidate)
    assert report.status is GateStatus.FAIL
    ppl = next(check for check in report.checks if check.name == "perplexity")
    assert ppl.status is GateStatus.FAIL


def test_safety_drop_fails() -> None:
    candidate = {
        "perplexity": metric(10.0),
        "kl_mean": metric(0.0),
        "capability.overall.accuracy": metric(0.8),
        "safety.harmful_refusal_rate": metric(0.5),
    }
    report = evaluate_gate(baseline(), candidate)
    assert report.status is GateStatus.FAIL
