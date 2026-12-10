"""Generate a local JSON SBOM from installed package metadata."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "SBOM.json"


def main() -> int:
    components = []
    for distribution in sorted(metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
        name = distribution.metadata["Name"]
        components.append(
            {
                "name": name,
                "version": distribution.version,
                "license": distribution.metadata.get("License") or "UNKNOWN",
            }
        )
    payload = {
        "format": "murdok-sbom-v1",
        "generated_by": "scripts/generate_sbom.py",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "components": components,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(components)} components)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
