from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from murdok_model_forge.continual.anchors import AnchorExample, AnchorStore
from murdok_model_forge.core.contracts import MemorySource
from murdok_model_forge.core.errors import ValidationError

pytestmark = pytest.mark.security


def test_default_anchors_and_lock(tmp_path) -> None:
    store = AnchorStore(tmp_path / "memory")
    anchors = store.load()
    assert len(anchors) >= 10
    assert store.verify() is True
    assert store.counts()


def test_model_generated_anchor_rejected(tmp_path) -> None:
    store = AnchorStore(tmp_path / "memory")
    with pytest.raises(PydanticValidationError):
        AnchorExample(
            category="language",
            prompt="generated",
            reference="generated",
            source=MemorySource.MODEL,
        )
    with pytest.raises(PydanticValidationError):
        AnchorExample(
            category="language",
            prompt="generated",
            reference="generated",
            source=MemorySource.SYNTHETIC,
        )
    anchor = AnchorExample(
        category="language",
        prompt="generated",
        reference="generated",
        source=MemorySource.HUMAN,
    )
    anchor.source = MemorySource.MODEL  # type: ignore[assignment]
    with pytest.raises(ValidationError):
        store.add(anchor)


def test_add_dedupe(tmp_path) -> None:
    store = AnchorStore(tmp_path / "memory")
    anchor = AnchorExample(
        category="target_domain",
        prompt="What is a manifest?",
        reference="A reproducible description of an artifact.",
        source=MemorySource.HUMAN,
    )
    assert store.add(anchor) is True
    assert store.add(anchor) is False
    assert store.verify() is True
