from __future__ import annotations

import pytest
import torch

from murdok_model_forge.compression.quantization import (
    quantize_int8,
    quantize_state_dict_groupwise,
    unsupported_format,
)
from murdok_model_forge.core.errors import NotAvailableError

pytestmark = pytest.mark.numerical


def test_int8_roundtrip_error() -> None:
    torch.manual_seed(5)
    weight = torch.randn(32, 64)
    quantized = quantize_int8(weight, group_size=32)
    restored = quantized.dequantize()
    assert restored.shape == weight.shape
    relative = (restored - weight).norm() / weight.norm()
    assert relative < 0.02
    assert quantized.values.dtype == torch.int8
    assert quantized.storage_bytes < weight.numel() * 4


def test_groupwise_state_dict() -> None:
    torch.manual_seed(6)
    state = {
        "layer.weight": torch.randn(32, 64),
        "bias": torch.randn(32),
        "small": torch.randn(4, 4),
    }
    quantized, errors = quantize_state_dict_groupwise(state, group_size=32, min_elements=32)
    assert "layer.weight" in quantized
    assert "bias" not in quantized
    assert "small" not in quantized
    assert errors[0].quantized_bytes < errors[0].original_bytes


def test_gguf_not_promised() -> None:
    with pytest.raises(NotAvailableError):
        unsupported_format("gguf")
