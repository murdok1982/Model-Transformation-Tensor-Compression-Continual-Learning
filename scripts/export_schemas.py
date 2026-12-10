"""Export the Pydantic contracts as JSON Schema files."""

from __future__ import annotations

import json
from pathlib import Path

from murdok_model_forge.artifacts.manifests import manifest_schema
from murdok_model_forge.core.contracts import (
    ArtifactManifest,
    EvaluationReport,
    GateReport,
    ModelRecord,
    ModelState,
    TransformationRecord,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "schemas"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    payloads = {
        "artifact_manifest.schema.json": manifest_schema(),
        "model_record.schema.json": ModelRecord.model_json_schema(),
        "evaluation_report.schema.json": EvaluationReport.model_json_schema(),
        "gate_report.schema.json": GateReport.model_json_schema(),
        "transformation.schema.json": TransformationRecord.model_json_schema(),
        "artifact_manifest.model.schema.json": ArtifactManifest.model_json_schema(),
        "model_state.schema.json": {
            "type": "string",
            "enum": [state.value for state in ModelState],
        },
    }
    for name, schema in payloads.items():
        (OUT / name).write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {OUT / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
