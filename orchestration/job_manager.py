"""Resumable JSON-backed job manager for Colab GPU and local pipeline stages."""
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from video_generation.base import JobState


class SceneJob(BaseModel):
    job_id: str
    scene_id: str
    state: JobState = JobState.PENDING
    attempts: int = 0
    max_attempts: int = 3
    output_path: Optional[str] = None
    error: Optional[str] = None
    updated_at: float = Field(default_factory=time.time)


class JobManager:
    """Tracks per-scene generation jobs so interrupted runs resume without regenerating completed scenes."""

    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.jobs: Dict[str, SceneJob] = {}
        self.load()

    def load(self) -> None:
        if self.state_file.exists():
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.jobs = {k: SceneJob.model_validate(v) for k, v in raw.items()}

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in self.jobs.items()}
        self.state_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def enqueue(self, job_id: str, scene_id: str, max_attempts: int = 3) -> SceneJob:
        if job_id in self.jobs and self.jobs[job_id].state == JobState.COMPLETED:
            return self.jobs[job_id]
        job = SceneJob(
            job_id=job_id, scene_id=scene_id, state=JobState.QUEUED, max_attempts=max_attempts
        )
        self.jobs[job_id] = job
        self.save()
        return job

    def mark_running(self, job_id: str) -> SceneJob:
        job = self.jobs[job_id]
        job.state = JobState.RUNNING
        job.attempts += 1
        job.updated_at = time.time()
        self.save()
        return job

    def mark_completed(self, job_id: str, output_path: str) -> SceneJob:
        job = self.jobs[job_id]
        job.state = JobState.COMPLETED
        job.output_path = output_path
        job.error = None
        job.updated_at = time.time()
        self.save()
        return job

    def mark_failed(self, job_id: str, error: str) -> SceneJob:
        job = self.jobs[job_id]
        job.state = JobState.FAILED
        job.error = error
        job.updated_at = time.time()
        self.save()
        return job

    def pending_or_retryable(self) -> List[SceneJob]:
        return [
            j
            for j in self.jobs.values()
            if j.state in (JobState.PENDING, JobState.QUEUED, JobState.FAILED)
            and j.attempts < j.max_attempts
        ]
