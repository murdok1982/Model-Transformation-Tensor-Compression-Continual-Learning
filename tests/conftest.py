"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from murdok_model_forge.core.config import ForgeSettings
from murdok_model_forge.services import ForgeContext, ForgeService
from tests.fixtures.tiny_model import build_tiny_model


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("tiny-model") / "model"
    build_tiny_model(directory, seed=7, layers=2)
    return directory


@pytest.fixture
def settings(tmp_path: Path) -> ForgeSettings:
    return ForgeSettings(
        storage_root=tmp_path / "storage",
        device="cpu",
        dtype="float32",
        allow_network=False,
        job_workers=1,
    )


@pytest.fixture
def context(settings: ForgeSettings) -> ForgeContext:
    ctx = ForgeContext(settings)
    yield ctx
    ctx.shutdown()


@pytest.fixture
def service(context: ForgeContext) -> ForgeService:
    return ForgeService(context)


@pytest.fixture
def imported_model(service: ForgeService, tiny_model_dir: Path, tmp_path: Path) -> str:
    copy = tmp_path / "imports" / "tiny"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(tiny_model_dir, copy)
    record = service.import_model(str(copy), name="tiny-test")
    return record.model_id
