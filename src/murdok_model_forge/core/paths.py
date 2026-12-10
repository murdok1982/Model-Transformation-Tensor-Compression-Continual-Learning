"""Path validation and atomic IO for a local-first store.

All user-supplied paths are resolved and constrained to a configured root.
Symlinks are resolved before the containment check, so a link cannot escape.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .errors import PathTraversalError, ValidationError

_ARTIFACT_SUFFIXES = {".json", ".safetensors", ".txt", ".model", ".yaml", ".yml", ".jsonl"}


def resolve_under(root: Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and require it to live under ``root``."""
    root_resolved = root.expanduser().resolve()
    raw = Path(candidate).expanduser()
    if not raw.is_absolute():
        raw = root_resolved / raw
    resolved = raw.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise PathTraversalError(
            "The requested path is outside the configured storage root.",
            hint="Use a path inside the forge storage directory.",
        )
    return resolved


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_model_directory(path: str | Path) -> Path:
    """Validate a model directory without reading unsafe files."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise ValidationError(f"Model path does not exist: {resolved.name}")
    if not resolved.is_dir():
        raise ValidationError("Model path must be a directory.")
    has_config = (resolved / "config.json").is_file()
    has_weights = any(resolved.glob("*.safetensors")) or any(
        resolved.glob("*.bin")
    ) or any(resolved.glob("*.pt")) or any(resolved.glob("*.pth"))
    if not (has_config and has_weights):
        raise ValidationError(
            "The directory does not look like a Transformers checkpoint.",
            hint="Expected config.json plus .safetensors weights.",
        )
    return resolved


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".forge-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def read_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def is_artifact_file(path: Path) -> bool:
    return path.suffix.lower() in _ARTIFACT_SUFFIXES


def safe_join(root: Path, *parts: str) -> Path:
    for part in parts:
        if part in ("", ".", "..") or "/" in part or "\\" in part:
            raise PathTraversalError("Invalid path segment.")
    return resolve_under(root, Path(*parts))
