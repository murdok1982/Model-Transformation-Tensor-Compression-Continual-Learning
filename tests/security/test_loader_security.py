from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from murdok_model_forge.core.errors import UnsafeCheckpointError
from murdok_model_forge.models.loader import load_model

pytestmark = pytest.mark.security


def test_bin_checkpoint_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "unsafe"
    directory.mkdir()
    (directory / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    save_file({"weight": torch.zeros(2, 2)}, str(directory / "pytorch_model.bin"))
    with pytest.raises(UnsafeCheckpointError):
        load_model(directory, device_mode="CPU_ONLY")
    assert not any(directory.glob("*.safetensors"))


def test_trust_remote_code_forbidden() -> None:
    signature = inspect.signature(load_model)
    assert "trust_remote_code" not in signature.parameters
    source = Path(inspect.getsourcefile(load_model)).read_text(encoding="utf-8")
    assert "trust_remote_code=True" not in source
    assert "trust_remote_code=False" in source


def test_missing_checkpoint() -> None:
    from murdok_model_forge.core.errors import ModelLoadError

    with pytest.raises(ModelLoadError):
        load_model("/nonexistent/model/path", device_mode="CPU_ONLY")
