from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.compression.quantization import (
    quantize_model_inplace,
    unsupported_format,
)
from murdok_model_forge.core.errors import NotAvailableError
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.unit


def test_gguf_not_promised() -> None:
    with pytest.raises(NotAvailableError):
        unsupported_format("gguf")
    with pytest.raises(NotAvailableError):
        unsupported_format("awq")


def test_int8_in_place_refused(tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    with pytest.raises(NotAvailableError):
        quantize_model_inplace(loaded.model, "int8")
