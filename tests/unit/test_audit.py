from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.core.audit import AuditLog

pytestmark = pytest.mark.unit


def test_audit_redaction(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    entry = log.record(
        "inference.generate",
        subject="mdl_test",
        outcome="ok",
        detail={
            "prompt": "my private prompt",
            "api_key": "sk-supersecretvalue123456",
            "path": "/home/alice/private/model",
            "tokens": 12,
        },
    )
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "private prompt" not in text
    assert "supersecret" not in text
    assert "/home/alice" not in text
    assert entry["detail"]["tokens"] == 12
    assert entry["detail"]["prompt"] == "[REDACTED_PROMPT]"


def test_audit_recent_order(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record("a")
    log.record("b")
    recent = log.recent(10)
    assert recent[0]["action"] == "b"
    assert len(recent) == 2
