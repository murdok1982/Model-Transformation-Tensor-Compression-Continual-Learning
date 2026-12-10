"""Append-only, redacted audit log."""

from __future__ import annotations

import json
import os
import threading
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .redaction import redact_mapping, redact_text


class AuditLog:
    """Thread-safe JSONL audit log with restrictive permissions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600)
        # Some filesystems (exFAT) do not implement chmod; the log is still append-only.
        with suppress(OSError):
            os.chmod(path, 0o600)

    def record(
        self,
        action: str,
        *,
        subject: str = "",
        outcome: str = "ok",
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "action": redact_text(action, max_length=120),
            "subject": redact_text(subject, max_length=200),
            "outcome": redact_text(outcome, max_length=60),
            "detail": redact_mapping(detail or {}),
        }
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return entry

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()[-limit:]
        entries: list[dict[str, Any]] = []
        for line in lines:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:  # pragma: no cover - corrupted line
                continue
        return list(reversed(entries))


__all__ = ["AuditLog"]
