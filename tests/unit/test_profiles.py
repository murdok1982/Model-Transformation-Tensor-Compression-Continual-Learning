from __future__ import annotations

import pytest

from murdok_model_forge.ablation.profiles import get_profile
from murdok_model_forge.core.errors import ValidationError

pytestmark = pytest.mark.unit


def test_profile_bounds() -> None:
    for name in ("CONSERVATIVE", "BALANCED", "RESEARCH"):
        profile = get_profile(name)
        assert 0.0 <= profile.layer_start < profile.layer_end <= 1.0
        assert 0.0 <= profile.scale <= 1.0
        assert profile.target_kinds
    conservative = get_profile("CONSERVATIVE")
    research = get_profile("RESEARCH")
    assert conservative.scale < research.scale
    assert conservative.max_kl < research.max_kl


def test_custom_profile_requires_parameters() -> None:
    with pytest.raises(ValidationError):
        get_profile("CUSTOM")
    custom = get_profile("CUSTOM", {"scale": 0.4, "layer_start": 0.2, "layer_end": 0.7})
    assert custom.scale == 0.4
    assert custom.name == "CUSTOM"


def test_invalid_profile_values() -> None:
    with pytest.raises(ValidationError):
        get_profile("CUSTOM", {"scale": 2.0, "layer_start": 0.0, "layer_end": 1.0})
    with pytest.raises(ValidationError):
        get_profile("CUSTOM", {"scale": 0.5, "layer_start": 0.9, "layer_end": 0.2})


def test_unknown_profile() -> None:
    with pytest.raises(ValidationError):
        get_profile("TURBO")
