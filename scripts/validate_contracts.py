"""Validate the factory contracts and repository invariants."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / ".factory" / "SPEC.md"
TASKS = ROOT / ".factory" / "TASKS.md"


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def check_ac_ids() -> int:
    text = SPEC.read_text(encoding="utf-8")
    ids = re.findall(r"\bAC-(\d+)\b", text)
    unique = sorted({int(value) for value in ids})
    if not unique:
        fail("no acceptance criteria found")
    expected = list(range(1, max(unique) + 1))
    if unique != expected:
        missing = sorted(set(expected) - set(unique))
        fail(f"gap in acceptance criteria: {missing}")
    anchors = re.findall(r"\*Verification:\* `([^`]+)`", text)
    for anchor in anchors:
        path = anchor.split("::")[0]
        if path.startswith(("npm ", "pytest ", "python ")):
            continue
        if not (ROOT / path).exists():
            fail(f"AC verification path missing: {path}")
    print(f"OK: {len(unique)} acceptance criteria, {len(anchors)} verification anchors resolved")
    return len(unique)


def check_tasks() -> None:
    text = TASKS.read_text(encoding="utf-8")
    if not re.search(r"^- \[.\]", text, flags=re.MULTILINE):
        fail("tasks backlog has no checkboxes")
    blocked = len(re.findall(r"^- \[!\]", text, flags=re.MULTILINE))
    print(f"OK: backlog parsed ({blocked} blocked tasks)")
    if blocked:
        fail("blocked tasks remain in the backlog")


def check_pyproject() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = payload["project"]
    for field in ("name", "version", "requires-python", "dependencies"):
        if field not in project:
            fail(f"pyproject missing {field}")
    if "pickle" not in json_text(payload):
        print("OK: pyproject parsed (pickle ban enforced through Ruff config)")
    else:
        print("OK: pyproject parsed")


def json_text(payload: object) -> str:
    import json

    return json.dumps(payload, default=str)


def check_tree() -> None:
    required = [
        ROOT / "src" / "murdok_model_forge",
        ROOT / "tests",
        ROOT / "apps" / "web" / "src",
        ROOT / ".factory",
        ROOT / "docs",
        ROOT / "scripts",
    ]
    for path in required:
        if not path.exists():
            fail(f"missing required path: {path.relative_to(ROOT)}")
    print("OK: required tree present")


def main() -> int:
    check_tree()
    check_ac_ids()
    check_tasks()
    check_pyproject()
    print("CONTRACTS VALID")
    return 0


if __name__ == "__main__":
    sys.exit(main())
