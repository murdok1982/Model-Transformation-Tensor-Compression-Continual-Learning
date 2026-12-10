"""In-process event bus and bounded job manager for long operations."""

from __future__ import annotations

import logging
import threading
import traceback
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .contracts import JobRecord, JobState, utc_now
from .errors import ForgeError
from .redaction import safe_exception

logger = logging.getLogger(__name__)


class EventBus:
    """Publish progress events to in-process subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[Callable[[dict[str, Any]], None]]] = defaultdict(list)

    def subscribe(self, topic: str, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._subscribers[topic].append(callback)

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        with self._lock:
            callbacks = list(self._subscribers.get(topic, ()))
            callbacks += list(self._subscribers.get("*", ()))
        for callback in callbacks:
            try:
                callback(payload)
            except Exception as exc:  # pragma: no cover - subscriber must not break work
                logger.warning("Event subscriber failed: %s", type(exc).__name__)
                continue


class JobManager:
    """Bounded thread pool with a job registry and cancellation flags."""

    def __init__(self, workers: int = 2, *, events: EventBus | None = None) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="forge-job")
        self._jobs: dict[str, JobRecord] = {}
        self._cancel: set[str] = set()
        self._lock = threading.Lock()
        self.events = events or EventBus()

    def submit(self, kind: str, fn: Callable[[JobRecord], dict[str, Any]]) -> JobRecord:
        job = JobRecord(kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def runner() -> None:
            self._update(job.id, state=JobState.RUNNING, progress=0.05, message="running")
            try:
                result = fn(job)
                self._update(
                    job.id,
                    state=JobState.SUCCEEDED,
                    progress=1.0,
                    message="completed",
                    result=result,
                    finished_at=utc_now(),
                )
            except ForgeError as exc:
                self._update(
                    job.id,
                    state=JobState.FAILED,
                    message=safe_exception(exc),
                    error=exc.to_dict(),
                    finished_at=utc_now(),
                )
            except Exception as exc:
                self._update(
                    job.id,
                    state=JobState.FAILED,
                    message="Unexpected job failure",
                    error={"code": "JOB_FAILED", "message": safe_exception(exc)},
                    finished_at=utc_now(),
                )
                traceback.print_exc()

        self._pool.submit(runner)
        return job

    def progress(self, job_id: str, value: float, message: str = "") -> None:
        self._update(job_id, progress=max(0.0, min(1.0, value)), message=message)
        self.events.publish(job_id, {"job_id": job_id, "progress": value, "message": message})

    def cancel(self, job_id: str) -> None:
        with self._lock:
            self._cancel.add(job_id)

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancel

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            updated = job.model_copy(update=fields)
            self._jobs[job_id] = updated
        self.events.publish("jobs", {"job": updated.model_dump(mode="json")})

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


__all__ = ["EventBus", "JobManager"]
