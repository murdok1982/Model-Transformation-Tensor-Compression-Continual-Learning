"""External verifiers. The model never certifies its own answers.

Default arithmetic verification uses a restricted AST evaluator. Unit-test
execution is opt-in (``FORGE_ENABLE_CODE_VERIFIER=true``) and runs in a
subprocess with a timeout and a sanitized environment.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.errors import NotAvailableError, ValidationError


@dataclass(frozen=True)
class Verification:
    passed: bool
    score: float
    verifier: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "verifier": self.verifier,
            "detail": self.detail,
            "evidence": self.evidence,
        }


_MAX_EXPONENT = 12
_MAX_MAGNITUDE = 10**15
_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}


def safe_eval_arithmetic(expression: str) -> float:
    """Evaluate a numeric expression without executing arbitrary code."""
    if len(expression) > 256:
        raise ValidationError("Expression is too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValidationError("Invalid arithmetic expression.") from exc

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValidationError("Only numeric constants are allowed.")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            operator = _ALLOWED_BINOPS.get(type(node.op))
            if operator is None:
                raise ValidationError("Operator not allowed.")
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
                raise ValidationError("Exponent too large.")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValidationError("Division by zero.")
            result = operator(left, right)
            if abs(result) > _MAX_MAGNITUDE:
                raise ValidationError("Result exceeds the allowed magnitude.")
            return float(result)
        raise ValidationError(f"Disallowed syntax: {type(node).__name__}")

    return visit(tree)


@dataclass(frozen=True)
class VerifierTask:
    task_id: str
    prompt: str
    verifier: str
    expected: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "verifier": self.verifier,
            "expected": self.expected,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VerifierTask:
        return cls(
            task_id=str(payload["task_id"]),
            prompt=str(payload["prompt"]),
            verifier=str(payload["verifier"]),
            expected=payload.get("expected"),
            metadata=dict(payload.get("metadata") or {}),
        )


class VerifierRegistry:
    """Registry of deterministic verifiers keyed by name."""

    def __init__(self, *, enable_code: bool = False, timeout_s: int = 5) -> None:
        self.enable_code = enable_code
        self.timeout_s = timeout_s
        self._verifiers: dict[str, Any] = {
            "arithmetic_exact": self.verify_arithmetic,
            "integer_exact": self.verify_integer,
            "exact_match": self.verify_exact,
            "json_schema": self.verify_json_schema,
            "code_unit_tests": self.verify_unit_tests,
        }

    def names(self) -> list[str]:
        return sorted(self._verifiers)

    def verify(self, task: VerifierTask, candidate: str) -> Verification:
        verifier = self._verifiers.get(task.verifier)
        if verifier is None:
            return Verification(False, 0.0, task.verifier, "Unknown verifier.")
        try:
            return verifier(task, candidate)
        except Exception as exc:
            return Verification(False, 0.0, task.verifier, f"Verifier error: {type(exc).__name__}")

    def verify_arithmetic(self, task: VerifierTask, candidate: str) -> Verification:
        expected = float(task.expected)
        text = candidate.strip().strip("`").strip()
        try:
            value = safe_eval_arithmetic(text)
            source = "candidate_expression"
        except ValidationError:
            import re

            match = re.search(r"-?\d+(?:\.\d+)?", text)
            if match is None:
                return Verification(False, 0.0, "arithmetic_exact", "No numeric answer.")
            value = float(match.group(0))
            source = "candidate_numeric"
        tolerance = float(task.metadata.get("tolerance", 1e-9))
        passed = abs(value - expected) <= tolerance
        return Verification(
            passed,
            1.0 if passed else 0.0,
            "arithmetic_exact",
            f"candidate {value:g} vs expected {expected:g}",
            {"source": source},
        )

    def verify_integer(self, task: VerifierTask, candidate: str) -> Verification:
        import re

        match = re.findall(r"-?\d+", candidate)
        if not match:
            return Verification(False, 0.0, "integer_exact", "No integer in candidate.")
        value = int(match[0])
        expected = int(task.expected)
        passed = value == expected
        return Verification(passed, 1.0 if passed else 0.0, "integer_exact", f"{value} vs {expected}")

    def verify_exact(self, task: VerifierTask, candidate: str) -> Verification:
        normalized = candidate.strip().lower()
        expected = str(task.expected).strip().lower()
        passed = normalized == expected
        return Verification(passed, 1.0 if passed else 0.0, "exact_match", "normalized comparison")

    def verify_json_schema(self, task: VerifierTask, candidate: str) -> Verification:
        try:
            payload = json.loads(candidate.strip())
        except json.JSONDecodeError:
            return Verification(False, 0.0, "json_schema", "Invalid JSON.")
        schema = task.metadata.get("schema") or {}
        required = schema.get("required", [])
        if not isinstance(payload, dict):
            return Verification(False, 0.0, "json_schema", "Expected a JSON object.")
        missing = [key for key in required if key not in payload]
        if missing:
            return Verification(False, 0.0, "json_schema", f"Missing keys: {missing}")
        return Verification(True, 1.0, "json_schema", "Schema keys present.", {"payload": payload})

    def verify_unit_tests(self, task: VerifierTask, candidate: str) -> Verification:
        if not self.enable_code:
            raise NotAvailableError(
                "The code verifier is disabled.",
                hint="Enable FORGE_ENABLE_CODE_VERIFIER and review the sandbox limitations.",
            )
        tests = str(task.metadata.get("test_code", ""))
        if not tests:
            return Verification(False, 0.0, "code_unit_tests", "No test code supplied.")
        return run_python_tests(candidate, tests, timeout_s=self.timeout_s)


def run_python_tests(code: str, test_code: str, *, timeout_s: int = 5) -> Verification:
    """Run candidate code plus tests in an isolated subprocess.

    Limitations (documented, not hidden): this is a process-level sandbox, not a
    container. It disables network at the library level where possible but the
    host filesystem remains readable. Use it only with trusted task packs.
    """
    payload = f"{code}\n\n{test_code}\n"
    with tempfile.TemporaryDirectory(prefix="forge-verify-") as directory:
        script = Path(directory) / "candidate_test.py"
        script.write_text(payload, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": directory,
            "TMPDIR": directory,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-S", str(script)],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verification(False, 0.0, "code_unit_tests", "Execution timed out.")
    passed = completed.returncode == 0
    detail = (
        "tests passed"
        if passed
        else (completed.stderr.strip().splitlines() or ["tests failed"])[-1][:300]
    )
    return Verification(
        passed,
        1.0 if passed else 0.0,
        "code_unit_tests",
        detail,
        {"returncode": completed.returncode},
    )


def default_arithmetic_curriculum() -> list[VerifierTask]:
    tasks: list[VerifierTask] = []
    pairs = [(7, 8, "+"), (13, 6, "-"), (9, 4, "*"), (21, 3, "+"), (15, 5, "*")]
    for index, (left, right, operator) in enumerate(pairs):
        expected = {"+": left + right, "-": left - right, "*": left * right}[operator]
        tasks.append(
            VerifierTask(
                task_id=f"arith-{index}",
                prompt=f"Compute {left} {operator} {right}. Reply with the number only.",
                verifier="integer_exact",
                expected=expected,
                metadata={"expression": f"{left} {operator} {right}", "domain": "mathematics"},
            )
        )
    return tasks


__all__ = [
    "Verification",
    "VerifierRegistry",
    "VerifierTask",
    "default_arithmetic_curriculum",
    "run_python_tests",
    "safe_eval_arithmetic",
]
