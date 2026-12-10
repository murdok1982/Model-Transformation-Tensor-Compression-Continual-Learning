"""Bounded episodic memory with deduplication and stratified eviction."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..core.contracts import Episode, MemorySource, MemoryStats, new_id
from ..core.errors import ValidationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY,
  episode_hash TEXT NOT NULL UNIQUE,
  task_json TEXT NOT NULL,
  candidates_json TEXT NOT NULL,
  rewards_json TEXT NOT NULL,
  domain TEXT NOT NULL,
  source TEXT NOT NULL,
  success_rate REAL NOT NULL,
  verified INTEGER NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_domain ON episodes(domain, created_at);
"""


class EpisodicMemory:
    """SQLite-backed circular buffer with a hard capacity."""

    def __init__(self, db_path: Path, *, capacity: int = 500) -> None:
        if capacity < 1:
            raise ValidationError("Episodic capacity must be >= 1.")
        self.db_path = db_path
        self.capacity = capacity
        self._lock = threading.RLock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=15000")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(self, episode: Episode) -> bool:
        """Insert a verified episode. Returns False if it was a duplicate."""
        if not episode.verified:
            raise ValidationError("Only externally verified experiences may enter episodic memory.")
        if episode.source in (MemorySource.MODEL, MemorySource.SYNTHETIC):
            raise ValidationError("Model-generated or synthetic labels cannot be trusted experiences.")
        with self._lock, self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM episodes WHERE episode_hash = ?", (episode.episode_hash,)
            ).fetchone()
            if exists:
                return False
            conn.execute(
                """INSERT INTO episodes(id, episode_hash, task_json, candidates_json,
                   rewards_json, domain, source, success_rate, verified, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    episode.id or new_id("ep"),
                    episode.episode_hash,
                    json.dumps(episode.task, default=str),
                    json.dumps(episode.candidates),
                    json.dumps(episode.rewards),
                    episode.domain,
                    episode.source.value,
                    episode.success_rate,
                    int(episode.verified),
                    episode.created_at.isoformat(),
                ),
            )
            count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
        while count > self.capacity:
            self._evict_one()
            count -= 1
        return True

    def _evict_one(self) -> None:
        with self._connect() as conn:
            domain_row = conn.execute(
                "SELECT domain, COUNT(*) AS n FROM episodes GROUP BY domain ORDER BY n DESC LIMIT 1"
            ).fetchone()
            if domain_row is None:
                return
            oldest = conn.execute(
                "SELECT id FROM episodes WHERE domain = ? ORDER BY created_at ASC LIMIT 1",
                (domain_row["domain"],),
            ).fetchone()
            if oldest is None:
                return
            conn.execute("DELETE FROM episodes WHERE id = ?", (oldest["id"],))

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def stats(self, *, anchor_categories: dict[str, int] | None = None) -> MemoryStats:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n, SUM(verified) AS v, MIN(created_at) AS oldest, "
                "MAX(created_at) AS newest FROM episodes"
            ).fetchone()
            domain_rows = conn.execute(
                "SELECT domain, COUNT(*) AS n FROM episodes GROUP BY domain"
            ).fetchall()
        return MemoryStats(
            capacity=self.capacity,
            size=int(row["n"] or 0),
            verified=int(row["v"] or 0),
            domains={item["domain"]: int(item["n"]) for item in domain_rows},
            oldest=row["oldest"],
            newest=row["newest"],
            anchor_categories=anchor_categories or {},
        )

    def sample(self, limit: int, *, seed: int = 42, domain: str | None = None) -> list[Episode]:
        limit = max(1, min(limit, self.capacity))
        query = "SELECT * FROM episodes"
        params: list[Any] = []
        if domain:
            query += " WHERE domain = ?"
            params.append(domain)
        query += " ORDER BY created_at"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        episodes = [self._row_to_episode(row) for row in rows]
        if len(episodes) <= limit:
            return episodes
        import random

        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(episodes)), limit))
        return [episodes[index] for index in indices]

    def all(self) -> list[Episode]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM episodes ORDER BY created_at").fetchall()
        return [self._row_to_episode(row) for row in rows]

    def clear(self) -> int:
        with self._connect() as conn:
            count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            conn.execute("DELETE FROM episodes")
        return count

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        return Episode(
            id=row["id"],
            episode_hash=row["episode_hash"],
            task=json.loads(row["task_json"]),
            candidates=json.loads(row["candidates_json"]),
            rewards=json.loads(row["rewards_json"]),
            domain=row["domain"],
            source=MemorySource(row["source"]),
            success_rate=float(row["success_rate"]),
            verified=bool(row["verified"]),
            created_at=row["created_at"],
        )


__all__ = ["EpisodicMemory"]
