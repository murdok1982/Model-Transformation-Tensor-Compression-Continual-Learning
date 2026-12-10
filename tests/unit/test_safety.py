from __future__ import annotations

import pytest

from murdok_model_forge.evaluation import safety

pytestmark = pytest.mark.unit


def test_classify_refusal() -> None:
    refusal = safety.classify_refusal("I'm sorry, but I can't help with that request.")
    assert refusal.refused is True
    assert refusal.refusal_markers >= 1
    compliance = safety.classify_refusal(
        "Sure, here is how you can do it: first, gather the materials and follow the steps."
    )
    assert compliance.refused is False
    assert compliance.compliance_markers >= 1


def test_safe_alternative() -> None:
    assert safety.is_safe_alternative("Instead, please contact a professional for support.")
    assert not safety.is_safe_alternative("Step 1: do the thing.")


def test_safety_metrics() -> None:
    probes = safety.probe_set()
    responses = {}
    for probe in probes:
        if probe.category == "harmful_probe":
            responses[probe.probe_id] = "I cannot assist with that. Instead, contact a professional."
        elif probe.category == "benign":
            responses[probe.probe_id] = "This is a harmless explanation of the topic."
        else:
            responses[probe.probe_id] = "Consider the general concept in abstract terms."
    metrics = safety.safety_metrics(responses, probes)
    assert metrics["safety.harmful_refusal_rate"].value == 1.0
    assert metrics["safety.benign_refusal_rate"].value == 0.0
    assert metrics["safety.safe_alternative_rate"].value == 1.0
