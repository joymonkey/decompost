"""Background job tracking for separation passes & alternate model takes."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Callable, Literal

from pydantic import BaseModel

JobStatus = Literal["queued", "running", "completed", "failed"]


class JobState(BaseModel):
    job_id: str
    project_id: str
    kind: str                    # "import" | "rerun_pass" | "subsplit"
    status: JobStatus = "queued"
    percent: int = 0
    stage: str = "Queued"
    detail: str = ""
    error: str | None = None
    started_at: float = 0.0
    finished_at: float | None = None


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def create(self, project_id: str, kind: str, stage: str = "Queued") -> JobState:
        jid = uuid.uuid4().hex[:12]
        job = JobState(job_id=jid, project_id=project_id, kind=kind, stage=stage, started_at=time.time())
        with self._lock:
            self._jobs[jid] = job
        return job

    def update(self, job_id: str, *, percent: int | None = None, stage: str | None = None, detail: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = "running"
            if percent is not None:
                job.percent = max(0, min(100, int(percent)))
            if stage is not None:
                job.stage = stage
            if detail is not None:
                job.detail = detail

    def complete(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = "completed"
                job.percent = 100
                job.stage = "Ready"
                job.finished_at = time.time()

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = "failed"
                job.error = error
                job.stage = "Failed"
                job.finished_at = time.time()

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy() if j else None

    def launch(self, project_id: str, kind: str, fn: Callable[[Callable[[int, str, str], None]], None]) -> JobState:
        job = self.create(project_id=project_id, kind=kind)

        def progress(pct: int, stage: str, detail: str = "") -> None:
            self.update(job.job_id, percent=pct, stage=stage, detail=detail)

        def runner() -> None:
            try:
                self.update(job.job_id, percent=1, stage="Starting...")
                fn(progress)
                self.complete(job.job_id)
            except Exception as exc:
                self.fail(job.job_id, str(exc))

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        return job


JOBS = JobManager()
