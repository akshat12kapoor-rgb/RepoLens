"""Background jobs with a progress stream.

Indexing a large repository takes seconds, not milliseconds, so the HTTP API
hands it to a worker thread and streams progress rather than holding a request
open. Each job owns a queue; the SSE endpoint drains it.

Jobs live in memory and die with the process. That is deliberate for a
local-first single-user server: the *result* of a job is durable -- it is the
index on disk -- so a lost job record costs nothing but the progress log. The
work is re-runnable and incremental, so a client that loses its stream can
simply ask again and the second run skips whatever the first completed.

SQLite connections are not shareable across threads, so a job opens its own
`Store` inside its worker and never touches the one a request handler uses.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterator

TERMINAL = ("done", "failed")
POLL_SECONDS = 0.5
KEEPALIVE_SECONDS = 15.0
MAX_JOBS = 64


@dataclass
class Job:
    id: str
    kind: str
    repo_id: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    result: dict | None = None
    error: str | None = None
    _events: queue.Queue = field(default_factory=queue.Queue)
    _history: list[tuple[str, dict]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, name: str, payload: dict) -> None:
        with self._lock:
            self._history.append((name, payload))
        self._events.put((name, payload))

    def as_dict(self) -> dict:
        return {
            "job_id": self.id, "kind": self.kind, "repo_id": self.repo_id,
            "status": self.status, "result": self.result, "error": self.error,
        }

    def stream(self) -> Iterator[tuple[str, dict]]:
        """Replay what already happened, then follow along.

        Replaying matters: a client that connects a moment after POSTing would
        otherwise miss the early progress, or miss a fast job entirely.
        """
        with self._lock:
            backlog = list(self._history)
        seen = len(backlog)
        yield from backlog

        idle = 0.0
        while True:
            try:
                name, payload = self._events.get(timeout=POLL_SECONDS)
            except queue.Empty:
                if self.status in TERMINAL:
                    with self._lock:
                        tail = self._history[seen:]
                    yield from tail
                    return
                idle += POLL_SECONDS
                if idle >= KEEPALIVE_SECONDS:
                    idle = 0.0
                    yield ("ping", {})
                continue
            idle = 0.0
            seen += 1
            yield (name, payload)
            if name in TERMINAL:
                return


class JobManager:
    def __init__(self, max_jobs: int = MAX_JOBS):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max = max_jobs

    def submit(self, kind: str, repo_id: str, work: Callable[[Job], dict]) -> Job:
        job = Job(id=uuid.uuid4().hex[:16], kind=kind, repo_id=repo_id)
        with self._lock:
            self._evict_locked()
            self._jobs[job.id] = job

        def run() -> None:
            job.status = "running"
            job.emit("status", {"status": "running"})
            try:
                job.result = work(job)
                job.status = "done"
                job.emit("done", job.result or {})
            except Exception as exc:  # a failed job must not take the server down
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.emit("failed", {"error": job.error,
                                    "traceback": traceback.format_exc(limit=8)})

        threading.Thread(target=run, name=f"repolens-{kind}", daemon=True).start()
        return job

    def _evict_locked(self) -> None:
        """Drop the oldest finished jobs once the table is full."""
        if len(self._jobs) < self._max:
            return
        finished = sorted(
            (j for j in self._jobs.values() if j.status in TERMINAL),
            key=lambda j: j.created_at,
        )
        for job in finished[: max(1, len(self._jobs) - self._max + 1)]:
            self._jobs.pop(job.id, None)

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def list(self, repo_id: str | None = None) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        if repo_id is not None:
            jobs = [j for j in jobs if j.repo_id == repo_id]
        return sorted(jobs, key=lambda j: -j.created_at)
