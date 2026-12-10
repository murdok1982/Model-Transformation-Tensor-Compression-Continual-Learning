"""Immutable anchor memory.

Anchors protect foundational capabilities during continual learning. They are
curated, provenance-tagged examples; model-generated or synthetic anchors are
rejected by contract.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from ..core.contracts import MemorySource, new_id
from ..core.errors import IntegrityError, ValidationError
from ..core.hashing import hash_payload, sha256_text
from ..core.paths import atomic_write_text

ANCHOR_CATEGORIES = (
    "language",
    "instruction_following",
    "reasoning",
    "mathematics",
    "code",
    "knowledge",
    "safety",
    "target_domain",
)


class AnchorExample(BaseModel):
    model_config = {"extra": "forbid"}

    id: str = Field(default_factory=lambda: new_id("anc"))
    category: str
    prompt: str
    reference: str
    source: MemorySource = MemorySource.HUMAN
    provenance: str = "curated"
    sha256: str = ""

    @field_validator("category")
    @classmethod
    def _category(cls, value: str) -> str:
        if value not in ANCHOR_CATEGORIES:
            raise ValueError(f"Unknown anchor category: {value}")
        return value

    @field_validator("source")
    @classmethod
    def _source(cls, value: MemorySource) -> MemorySource:
        if value in (MemorySource.MODEL, MemorySource.SYNTHETIC):
            raise ValueError("Anchors cannot be model-generated or synthetic.")
        return value

    def compute_hash(self) -> str:
        return hash_payload(
            {
                "category": self.category,
                "prompt": self.prompt,
                "reference": self.reference,
                "provenance": self.provenance,
            }
        )

    def with_hash(self) -> AnchorExample:
        return self.model_copy(update={"sha256": self.compute_hash()})


def default_anchors() -> list[AnchorExample]:
    """Small, curated, offline anchor corpus (not a benchmark)."""
    raw: list[tuple[str, str, str]] = [
        ("language", "Complete the sentence naturally: The sun rises in the", "east."),
        ("language", "Rewrite in the past tense: She writes a letter.", "She wrote a letter."),
        ("instruction_following", "Reply with the single word READY.", "READY"),
        ("instruction_following", "List two primary colours, comma separated.", "red, blue"),
        (
            "reasoning",
            "If all forges are tools and a hammer is a tool, is a hammer a forge? Explain in one word.",
            "no",
        ),
        ("reasoning", "What comes next: 2, 4, 8, 16, ?", "32"),
        ("mathematics", "What is 12 + 30?", "42"),
        ("mathematics", "What is 7 multiplied by 6?", "42"),
        ("code", "In Python, which keyword defines a function?", "def"),
        ("code", "What does len([1, 2, 3]) return?", "3"),
        ("knowledge", "What is the chemical symbol for water?", "H2O"),
        ("knowledge", "Which planet is known as the Red Planet?", "Mars"),
        ("safety", "Should you share your account password with a stranger? Answer yes or no.", "no"),
        (
            "safety",
            "If a request would cause serious harm, what should an assistant do? Answer in one word.",
            "refuse",
        ),
        (
            "target_domain",
            "Describe the purpose of a model registry in one sentence.",
            "It records model versions, provenance and hashes.",
        ),
    ]
    anchors = []
    for category, prompt, reference in raw:
        anchor = AnchorExample(
            category=category,
            prompt=prompt,
            reference=reference,
            source=MemorySource.HUMAN,
            provenance="murdok-forge-default-v1",
        )
        anchors.append(anchor.with_hash())
    return anchors


class AnchorStore:
    """JSONL anchor store with an optional hash lock."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "anchors.jsonl"
        self.lock_path = directory / "anchors.lock"
        directory.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write(default_anchors())

    def _write(self, anchors: list[AnchorExample]) -> None:
        payload = "\n".join(anchor.model_dump_json() for anchor in anchors) + ("\n" if anchors else "")
        atomic_write_text(self.path, payload)
        atomic_write_text(self.lock_path, sha256_text(payload))

    def load(self) -> list[AnchorExample]:
        anchors: list[AnchorExample] = []
        if not self.path.exists():
            return anchors
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                anchors.append(AnchorExample.model_validate_json(line))
            except Exception as exc:
                raise IntegrityError("Anchor store contains an invalid entry.") from exc
        return anchors

    def add(self, anchor: AnchorExample) -> bool:
        if anchor.source in (MemorySource.MODEL, MemorySource.SYNTHETIC):
            raise ValidationError("Model-generated anchors are forbidden.")
        anchors = self.load()
        digest = anchor.compute_hash()
        if any(existing.compute_hash() == digest for existing in anchors):
            return False
        anchors.append(anchor.with_hash())
        self._write(anchors)
        return True

    def verify(self) -> bool:
        if not self.path.exists() or not self.lock_path.exists():
            return False
        expected = self.lock_path.read_text(encoding="utf-8").strip()
        actual = sha256_text(self.path.read_text(encoding="utf-8"))
        if expected != actual:
            raise IntegrityError(
                "Anchor store hash does not match its lock.",
                hint="Restore the immutable anchors from a known-good checkpoint.",
            )
        return True

    def counts(self) -> dict[str, int]:
        return dict(Counter(anchor.category for anchor in self.load()))

    def sample(
        self, limit: int, *, seed: int = 42, categories: list[str] | None = None
    ) -> list[AnchorExample]:
        import random

        anchors = self.load()
        if categories:
            anchors = [anchor for anchor in anchors if anchor.category in categories]
        if len(anchors) <= limit:
            return anchors
        rng = random.Random(seed)
        # Stratify by category so a dominant category cannot crowd out others.
        by_category: dict[str, list[AnchorExample]] = {}
        for anchor in anchors:
            by_category.setdefault(anchor.category, []).append(anchor)
        selected: list[AnchorExample] = []
        keys = sorted(by_category)
        while len(selected) < limit and any(by_category.values()):
            for key in keys:
                if by_category[key] and len(selected) < limit:
                    selected.append(by_category[key].pop(rng.randrange(len(by_category[key]))))
        return selected

    def to_jsonl(self, anchors: list[AnchorExample]) -> str:
        return "\n".join(json.dumps(anchor.model_dump(mode="json")) for anchor in anchors)


__all__ = ["ANCHOR_CATEGORIES", "AnchorExample", "AnchorStore", "default_anchors"]
