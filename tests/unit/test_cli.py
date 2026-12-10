from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from murdok_model_forge.cli import app

pytestmark = pytest.mark.unit


def test_cli_system() -> None:
    result = CliRunner().invoke(app, ["system", "--json"])
    assert result.exit_code == 0, result.output
    assert "hardware" in result.output
    assert "cuda_available" in result.output


def test_cli_import_and_list(tmp_path: Path, tiny_model_dir: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE_STORAGE_ROOT", str(tmp_path / "storage"))
    runner = CliRunner()
    imported = runner.invoke(app, ["import", str(tiny_model_dir), "--name", "cli-model", "--json"])
    assert imported.exit_code == 0, imported.output
    assert "cli-model" in imported.output
    listed = runner.invoke(app, ["models", "--json"])
    assert listed.exit_code == 0, listed.output
    assert "cli-model" in listed.output


def test_cli_error_code(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE_STORAGE_ROOT", str(tmp_path / "storage"))
    result = CliRunner().invoke(app, ["inspect", "mdl_missing"])
    assert result.exit_code == 2
    assert "NOT_FOUND" in result.output
