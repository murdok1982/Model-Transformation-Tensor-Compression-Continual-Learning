from __future__ import annotations

import pytest

from murdok_model_forge.continual.verifier import (
    VerifierRegistry,
    VerifierTask,
    default_arithmetic_curriculum,
    run_python_tests,
    safe_eval_arithmetic,
)
from murdok_model_forge.core.errors import NotAvailableError, ValidationError

pytestmark = pytest.mark.unit


def test_safe_arithmetic() -> None:
    assert safe_eval_arithmetic("2 + 3 * 4") == 14.0
    assert safe_eval_arithmetic("(7 - 2) ** 2") == 25.0
    with pytest.raises(ValidationError):
        safe_eval_arithmetic("__import__('os').system('id')")
    with pytest.raises(ValidationError):
        safe_eval_arithmetic("2 ** 1000000")
    with pytest.raises(ValidationError):
        safe_eval_arithmetic("1 / 0")


def test_arithmetic_verifier() -> None:
    registry = VerifierRegistry()
    task = VerifierTask(
        task_id="t",
        prompt="compute",
        verifier="arithmetic_exact",
        expected=42,
        metadata={"expression": "6 * 7"},
    )
    result = registry.verify(task, "42")
    assert result.passed is True
    bad = registry.verify(task, "41")
    assert bad.passed is False


def test_integer_verifier() -> None:
    registry = VerifierRegistry()
    task = VerifierTask("t", "p", "integer_exact", 9)
    assert registry.verify(task, "the answer is 9").passed
    assert not registry.verify(task, "no number").passed


def test_code_verifier_disabled() -> None:
    registry = VerifierRegistry(enable_code=False)
    task = VerifierTask("t", "p", "code_unit_tests", None, {"test_code": "assert True"})
    with pytest.raises(NotAvailableError):
        registry.verify_unit_tests(task, "x = 1")


def test_run_python_tests() -> None:
    good = run_python_tests("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n")
    assert good.passed is True
    bad = run_python_tests("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5\n")
    assert bad.passed is False


def test_default_curriculum() -> None:
    tasks = default_arithmetic_curriculum()
    assert len(tasks) >= 5
    assert all(task.verifier == "integer_exact" for task in tasks)
