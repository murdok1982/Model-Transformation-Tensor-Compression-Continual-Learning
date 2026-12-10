from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.core.errors import PathTraversalError, ValidationError
from murdok_model_forge.core.paths import resolve_under, safe_join, validate_model_directory

pytestmark = pytest.mark.security


def test_traversal_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(PathTraversalError):
        resolve_under(root, "../outside.txt")
    with pytest.raises(PathTraversalError):
        safe_join(root, "..", "escape")


def test_inside_path_allowed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = root / "models" / "a"
    target.mkdir(parents=True)
    assert resolve_under(root, target) == target.resolve()


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Filesystem does not support symlinks")
    with pytest.raises(PathTraversalError):
        resolve_under(root, link)


def test_model_directory_validation(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        validate_model_directory(tmp_path / "missing")
    directory = tmp_path / "model"
    directory.mkdir()
    with pytest.raises(ValidationError):
        validate_model_directory(directory)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"")
    assert validate_model_directory(directory) == directory
