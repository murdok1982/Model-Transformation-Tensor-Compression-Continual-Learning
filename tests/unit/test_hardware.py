from __future__ import annotations

import pytest

from murdok_model_forge.core.errors import ResourceError
from murdok_model_forge.hardware.detection import (
    HardwareProfile,
    detect_hardware,
    resolve_device,
    resolve_dtype,
)
from murdok_model_forge.hardware.planner import (
    plan_compression,
    plan_inference,
    plan_training,
    require_feasible,
)

pytestmark = pytest.mark.unit


def test_detect_hardware() -> None:
    profile = detect_hardware()
    assert profile.logical_cores >= 1
    assert profile.ram_total_bytes > 0
    assert "torch_version" in profile.to_public()


def test_cpu_device_resolution() -> None:
    profile = HardwareProfile(
        cpu="test",
        physical_cores=1,
        logical_cores=2,
        ram_total_bytes=8 * 1024**3,
        ram_available_bytes=4 * 1024**3,
        cuda_available=False,
        torch_version="test",
        platform="test",
    )
    assert resolve_device("CPU_ONLY", profile).type == "cpu"
    assert resolve_device("AUTO", profile).type == "cpu"
    with pytest.raises(Exception):
        resolve_device("GPU", profile)
    with pytest.raises(Exception):
        resolve_dtype("float16", resolve_device("CPU_ONLY", profile))


def test_planner_refuses_impossible() -> None:
    small = HardwareProfile(
        cpu="test",
        physical_cores=1,
        logical_cores=1,
        ram_total_bytes=1024,
        ram_available_bytes=100,
        cuda_available=False,
        torch_version="test",
        platform="test",
    )
    plan = plan_inference(10**9, small)
    assert plan.feasible is False
    with pytest.raises(ResourceError):
        require_feasible(plan)


def test_compression_plan_accounts_for_copies() -> None:
    profile = HardwareProfile(
        cpu="test",
        physical_cores=1,
        logical_cores=2,
        ram_total_bytes=64 * 1024**3,
        ram_available_bytes=32 * 1024**3,
        cuda_available=False,
        torch_version="test",
        platform="test",
    )
    plan = plan_compression(10_000_000, profile)
    assert plan.feasible is True
    assert plan.required_bytes > 10_000_000 * 4
    training = plan_training(10_000_000, profile, lora_parameters=10_000)
    assert training.feasible is True
