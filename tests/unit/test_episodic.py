from __future__ import annotations

import pytest

from murdok_model_forge.continual.episodic import EpisodicMemory
from murdok_model_forge.core.contracts import Episode, MemorySource
from murdok_model_forge.core.errors import ValidationError

pytestmark = pytest.mark.unit


def episode(index: int, domain: str = "math") -> Episode:
    return Episode(
        episode_hash=f"hash-{index}",
        task={"prompt": f"task {index}"},
        candidates=[f"answer {index}"],
        rewards=[1.0],
        domain=domain,
        source=MemorySource.VERIFIED_EXTERNAL,
        success_rate=1.0,
    )


def test_bounded_capacity(tmp_path) -> None:
    memory = EpisodicMemory(tmp_path / "memory.db", capacity=3)
    for index in range(6):
        memory.add(episode(index, domain="math" if index % 2 == 0 else "code"))
    assert memory.count() == 3
    stats = memory.stats()
    assert stats.size == 3
    assert stats.capacity == 3
    assert stats.domains


def test_dedupe(tmp_path) -> None:
    memory = EpisodicMemory(tmp_path / "memory.db", capacity=10)
    assert memory.add(episode(1)) is True
    assert memory.add(episode(1)) is False
    assert memory.count() == 1


def test_unverified_rejected(tmp_path) -> None:
    memory = EpisodicMemory(tmp_path / "memory.db", capacity=10)
    bad = episode(1).model_copy(update={"verified": False})
    with pytest.raises(ValidationError):
        memory.add(bad)
    synthetic = episode(2).model_copy(update={"source": MemorySource.SYNTHETIC})
    with pytest.raises(ValidationError):
        memory.add(synthetic)


def test_sample_and_clear(tmp_path) -> None:
    memory = EpisodicMemory(tmp_path / "memory.db", capacity=10)
    for index in range(5):
        memory.add(episode(index))
    sampled = memory.sample(2, seed=3)
    assert len(sampled) == 2
    assert len({item.id for item in sampled}) == 2
    assert memory.clear() == 5
    assert memory.count() == 0
