"""Streaming SHA-256 and deterministic hashing helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_CHUNK = 4 * 1024 * 1024
_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in _WEIGHT_SUFFIXES
    )


def sha256_model_dir(directory: Path) -> str:
    """Hash the weight files of a model directory.

    File names and contents are hashed in sorted order so the digest is stable
    across copies and independent of filesystem ordering.
    """
    digest = hashlib.sha256()
    files = weight_files(directory)
    if not files:
        raise FileNotFoundError(f"No weight files found under {directory.name}")
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def sha256_artifact_dir(directory: Path, *, exclude: set[str] | None = None) -> str:
    """Hash every artifact file except the manifest itself.

    This covers weights, config, tokenizer and plans, so swapping metadata
    cannot silently preserve the hash.
    """
    excluded = exclude or {"manifest.json"}
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name not in excluded
    )
    if not files:
        raise FileNotFoundError(f"No artifact files found under {directory.name}")
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def hash_payload(value: Any) -> str:
    return sha256_text(canonical_json(value))


def hash_mapping(mapping: dict[str, Any]) -> str:
    return hash_payload(mapping)


def hash_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def short_hash(value: str, length: int = 12) -> str:
    return value[:length]


__all__ = [
    "canonical_json",
    "hash_files",
    "hash_mapping",
    "hash_payload",
    "sha256_artifact_dir",
    "sha256_bytes",
    "sha256_file",
    "sha256_model_dir",
    "sha256_text",
    "short_hash",
    "weight_files",
]
