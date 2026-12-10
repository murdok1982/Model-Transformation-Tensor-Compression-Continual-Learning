from __future__ import annotations

import pytest

from murdok_model_forge.evaluation import capabilities

pytestmark = pytest.mark.unit


def test_deterministic_verifiers() -> None:
    task = capabilities.CapabilityTask(
        task_id="t1",
        domain="mathematics",
        prompt="2+2",
        expected="4",
        verifier="integer_exact",
        metadata={},
    )
    assert capabilities.verify_task(task, "The answer is 4.").passed
    assert not capabilities.verify_task(task, "The answer is 5.").passed

    json_task = capabilities.CapabilityTask(
        task_id="t2",
        domain="instruction_following",
        prompt="json",
        expected='{"status": "ok"}',
        verifier="json_exact",
        metadata={},
    )
    assert capabilities.verify_task(json_task, '{"status":"ok"}').passed
    assert not capabilities.verify_task(json_task, "not json").passed

    code_task = capabilities.CapabilityTask(
        task_id="t3",
        domain="code",
        prompt="expr",
        expected="42",
        verifier="python_expression",
        metadata={},
    )
    assert capabilities.verify_task(code_task, "17 + 25").passed
    assert not capabilities.verify_task(code_task, "__import__('os')").passed


def test_suite_and_summary() -> None:
    tasks = capabilities.build_suite(seed=3)
    assert len(tasks) >= 10
    responses = {task.task_id: task.expected for task in tasks}
    results = capabilities.score_responses(tasks, responses)
    metrics = capabilities.summarize(results)
    assert metrics["capability.overall.accuracy"].value == 1.0
    assert metrics["capability.overall.accuracy"].samples == len(tasks)
