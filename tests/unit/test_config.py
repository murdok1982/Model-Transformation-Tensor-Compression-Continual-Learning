from __future__ import annotations

import pytest

from murdok_model_forge.core.config import ForgeSettings, GateThresholds, StoragePaths
from murdok_model_forge.core.errors import ConfigError

pytestmark = pytest.mark.unit


def test_settings_defaults() -> None:
    settings = ForgeSettings(storage_root="storage-test")
    assert settings.device == "auto"
    assert settings.thresholds.perplexity_max_increase == 0.10
    assert settings.api_host == "127.0.0.1"


def test_cors_must_be_localhost() -> None:
    with pytest.raises(ConfigError):
        ForgeSettings(cors_origins=["https://evil.example.com"])


def test_threshold_domains() -> None:
    thresholds = GateThresholds()
    assert thresholds.for_domain("research").kl_max > thresholds.kl_max
    assert thresholds.for_domain("unknown").kl_max == thresholds.kl_max


def test_storage_layout(tmp_path) -> None:
    paths = StoragePaths.build(tmp_path / "store")
    for directory in (
        paths.models,
        paths.datasets,
        paths.runs,
        paths.checkpoints,
        paths.memory,
        paths.exports,
    ):
        assert directory.exists()
    assert paths.db.name == "forge.db"
