from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from murdok_model_forge.core.contracts import ModelRecord, ModelState
from murdok_model_forge.core.errors import ConflictError, NotFoundError, StateTransitionError
from murdok_model_forge.core.hashing import sha256_model_dir
from murdok_model_forge.models.registry import ModelRegistry

pytestmark = pytest.mark.unit


def make_record(model_id: str = "mdl_test", sha: str = "a" * 64, state: ModelState = ModelState.IMPORTED) -> ModelRecord:
    return ModelRecord(
        model_id=model_id,
        name="test model",
        architecture="LlamaForCausalLM",
        source="/tmp/source",
        parameters=1000,
        artifact_bytes=4000,
        sha256=sha,
        state=state,
        created_at=datetime.now(UTC),
    )


def test_register_and_hash(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.db")
    record = make_record()
    registry.register(record)
    fetched = registry.get(record.model_id)
    assert fetched.sha256 == record.sha256
    assert fetched.state is ModelState.IMPORTED
    moved = registry.transition(record.model_id, ModelState.INSPECTED)
    assert moved.state is ModelState.INSPECTED


def test_invalid_transition_rejected(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.db")
    registry.register(make_record())
    with pytest.raises(StateTransitionError):
        registry.transition("mdl_test", ModelState.CONSOLIDATED)
    assert registry.get("mdl_test").state is ModelState.IMPORTED


def test_hash_sensitivity(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    save_file({"w": torch.zeros(4, 4)}, str(first / "model.safetensors"))
    save_file({"w": torch.zeros(4, 4)}, str(second / "model.safetensors"))
    digest = sha256_model_dir(first)
    assert digest == sha256_model_dir(second)
    save_file({"w": torch.zeros(4, 4) + 1.0}, str(second / "model.safetensors"))
    assert digest != sha256_model_dir(second)
    assert len(digest) == 64


def test_list_ordering(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.db")
    registry.register(make_record("mdl_a", "a" * 64))
    registry.register(make_record("mdl_b", "b" * 64))
    models = registry.list_models()
    assert [model.model_id for model in models] == ["mdl_b", "mdl_a"]
    assert registry.count() == 2
    assert registry.state_counts() == {"IMPORTED": 2}


def test_delete_guard(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.db")
    parent = make_record("mdl_parent", "a" * 64)
    registry.register(parent)
    child = make_record("mdl_child", "b" * 64).model_copy(
        update={"parent_model_id": parent.model_id}
    )
    registry.register(child)
    with pytest.raises(ConflictError):
        registry.delete(parent.model_id)
    assert registry.get(parent.model_id)
    registry.delete(parent.model_id, force=True)
    with pytest.raises(NotFoundError):
        registry.get(parent.model_id)


def test_duplicate_id_rejected(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.db")
    registry.register(make_record())
    with pytest.raises(ConflictError):
        registry.register(make_record(sha="b" * 64))
