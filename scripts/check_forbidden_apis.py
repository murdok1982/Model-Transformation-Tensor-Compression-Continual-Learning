"""Fail if forbidden APIs or unsafe deserialization appear in source."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

FORBIDDEN = {
    "pickle": re.compile(r"\b(?:import|from)\s+pickle\b"),
    "dill": re.compile(r"\b(?:import|from)\s+dill\b"),
    "marshal": re.compile(r"\b(?:import|from)\s+marshal\b"),
    "unsafe_load": re.compile(r"\byaml\.load\s*\("),
    "trust_remote_code_true": re.compile(r"trust_remote_code\s*=\s*True"),
    "eval_call": re.compile(r"(?<![.\w])eval\s*\("),
}
ALLOWED = {
    "subprocess": (Path("continual/verifier.py"),),
}


def main() -> int:
    violations = 0
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(SRC)
        for name, pattern in FORBIDDEN.items():
            if pattern.search(text):
                print(f"FAIL {relative}: forbidden API {name}")
                violations += 1
        if re.search(r"\bimport\s+subprocess\b", text):
            allowed = any(str(relative).endswith(str(item)) for item in ALLOWED["subprocess"])
            if not allowed:
                print(f"FAIL {relative}: subprocess is not allowed here")
                violations += 1
    if violations:
        return 1
    print("OK: no forbidden APIs in src/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
