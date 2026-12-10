from __future__ import annotations

from pathlib import Path

import pytest

from murdok_model_forge.continual.sleep import SleepConfig, train_adapter
from murdok_model_forge.core.errors import EmptyMemoryError
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.unit


def test_empty_memory(tmp_path: Path, tiny_model_dir: Path) -> None:
    loaded = load_model(tiny_model_dir, device_mode="CPU_ONLY")
    with pytest.raises(EmptyMemoryError):
        train_adapter(loaded.model, loaded.tokenizer, [], [], config=SleepConfig(max_steps=1))
