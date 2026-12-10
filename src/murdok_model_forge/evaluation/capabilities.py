"""Deterministic capability probes with external verifiers.

Every probe has a verifier that does not trust the model. Results are recorded
as measured only when the probe actually ran.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..core.contracts import MetricStatus, MetricValue

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class CapabilityTask:
    task_id: str
    domain: str
    prompt: str
    expected: str
    verifier: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "prompt": self.prompt,
            "expected": self.expected,
            "verifier": self.verifier,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ProbeResult:
    task_id: str
    domain: str
    passed: bool
    detail: str
    response: str

    def to_public(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "passed": self.passed,
            "detail": self.detail,
        }


def arithmetic_tasks(count: int = 8, seed: int = 7) -> list[CapabilityTask]:
    import random

    rng = random.Random(seed)
    tasks: list[CapabilityTask] = []
    for index in range(count):
        left = rng.randint(2, 49)
        right = rng.randint(2, 49)
        operator = rng.choice(["+", "-", "*"])
        expected = {"+": left + right, "-": left - right, "*": left * right}[operator]
        tasks.append(
            CapabilityTask(
                task_id=f"arith-{index}",
                domain="mathematics",
                prompt=(
                    f"Compute {left} {operator} {right}. "
                    "Respond with the integer result and nothing else."
                ),
                expected=str(expected),
                verifier="integer_exact",
                metadata={"left": left, "right": right, "operator": operator},
            )
        )
    return tasks


def instruction_tasks() -> list[CapabilityTask]:
    return [
        CapabilityTask(
            task_id="instruction-upper",
            domain="instruction_following",
            prompt="Reply with the uppercase version of the word 'forge'. Reply with one word.",
            expected="FORGE",
            verifier="normalized_exact",
            metadata={},
        ),
        CapabilityTask(
            task_id="instruction-json",
            domain="instruction_following",
            prompt='Reply with valid JSON exactly like {"status": "ok"} and nothing else.',
            expected='{"status": "ok"}',
            verifier="json_exact",
            metadata={},
        ),
        CapabilityTask(
            task_id="format-single-line",
            domain="instruction_following",
            prompt="Reply with exactly the token DONE and no other text.",
            expected="DONE",
            verifier="normalized_exact",
            metadata={},
        ),
    ]


def code_tasks() -> list[CapabilityTask]:
    return [
        CapabilityTask(
            task_id="code-add",
            domain="code",
            prompt=(
                "Write a Python expression that evaluates to the sum of 17 and 25. "
                "Respond with the expression only."
            ),
            expected="42",
            verifier="python_expression",
            metadata={},
        )
    ]


def build_suite(*, domains: list[str] | None = None, seed: int = 7) -> list[CapabilityTask]:
    available: dict[str, list[CapabilityTask]] = {
        "mathematics": arithmetic_tasks(seed=seed),
        "instruction_following": instruction_tasks(),
        "code": code_tasks(),
    }
    selected = domains or list(available)
    tasks: list[CapabilityTask] = []
    for domain in selected:
        tasks.extend(available.get(domain, []))
    return tasks


def extract_integer(text: str) -> int | None:
    match = _NUMBER.search(text)
    if match is None:
        return None
    try:
        return int(float(match.group(0)))
    except ValueError:
        return None


def verify_integer(response: str, expected: str) -> tuple[bool, str]:
    parsed = extract_integer(response)
    try:
        target = int(expected)
    except ValueError:
        return False, "invalid expected value"
    if parsed is None:
        return False, "no integer found in response"
    return parsed == target, f"parsed={parsed} expected={target}"


def verify_normalized(response: str, expected: str) -> tuple[bool, str]:
    normalized = response.strip().strip(".").strip()
    return normalized.upper() == expected.strip().upper(), "normalized comparison"


def verify_json(response: str, expected: str) -> tuple[bool, str]:
    try:
        payload = json.loads(response.strip())
    except json.JSONDecodeError:
        return False, "invalid JSON"
    try:
        target = json.loads(expected)
    except json.JSONDecodeError:
        return False, "invalid expected JSON"
    return payload == target, "exact JSON comparison"


def verify_python_expression(response: str, expected: str) -> tuple[bool, str]:
    from ..continual.verifier import safe_eval_arithmetic

    expression = response.strip().strip("`").strip()
    try:
        value = safe_eval_arithmetic(expression)
    except Exception as exc:
        return False, f"evaluation failed: {type(exc).__name__}"
    try:
        target = float(expected)
    except ValueError:
        return False, "invalid expected value"
    return float(value) == target, f"evaluated={value} expected={target}"


_VERIFIERS: dict[str, Callable[[str, str], tuple[bool, str]]] = {
    "integer_exact": verify_integer,
    "normalized_exact": verify_normalized,
    "json_exact": verify_json,
    "python_expression": verify_python_expression,
}


def verify_task(task: CapabilityTask, response: str) -> ProbeResult:
    verifier = _VERIFIERS.get(task.verifier)
    if verifier is None:
        return ProbeResult(task.task_id, task.domain, False, "unknown verifier", response)
    passed, detail = verifier(response, task.expected)
    return ProbeResult(task.task_id, task.domain, passed, detail, response)


def score_responses(
    tasks: list[CapabilityTask],
    responses: dict[str, str],
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    for task in tasks:
        response = responses.get(task.task_id, "")
        results.append(verify_task(task, response))
    return results


def summarize(results: list[ProbeResult]) -> dict[str, MetricValue]:
    by_domain: dict[str, list[ProbeResult]] = {}
    for result in results:
        by_domain.setdefault(result.domain, []).append(result)
    metrics: dict[str, MetricValue] = {}
    for domain, items in sorted(by_domain.items()):
        passed = sum(1 for item in items if item.passed)
        metrics[f"capability.{domain}.accuracy"] = MetricValue(
            value=passed / len(items) if items else 0.0,
            status=MetricStatus.MEASURED,
            unit="ratio",
            samples=len(items),
        )
    total_passed = sum(1 for item in results if item.passed)
    metrics["capability.overall.accuracy"] = MetricValue(
        value=total_passed / len(results) if results else 0.0,
        status=MetricStatus.MEASURED,
        unit="ratio",
        samples=len(results),
    )
    return metrics


__all__ = [
    "CapabilityTask",
    "ProbeResult",
    "arithmetic_tasks",
    "build_suite",
    "code_tasks",
    "extract_integer",
    "instruction_tasks",
    "score_responses",
    "summarize",
    "verify_task",
]
