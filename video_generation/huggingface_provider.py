"""Hugging Face Inference API video generation provider."""
import os
import uuid
from pathlib import Path
from typing import Dict

from video_generation.base import (
    JobState,
    VideoGenerationConfig,
    VideoGenerationJob,
    VideoGenerationProvider,
)


class HuggingFaceVideoProvider(VideoGenerationProvider):
    """Uses huggingface_hub.InferenceClient for hosted video models when available."""

    name = "huggingface"

    def __init__(self, model_id: str = "Wan-AI/Wan2.1-T2V-14B"):
        self.model_id = model_id
        self._jobs: Dict[str, VideoGenerationJob] = {}

    def _client(self):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN / HUGGINGFACE_TOKEN is not set")
        from huggingface_hub import InferenceClient

        return InferenceClient(api_key=token, timeout=180)

    def generate_from_text(
        self, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"hf_t2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=config.model_id or self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            client = self._client()
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            video_bytes = client.text_to_video(full_prompt, model=job.model_id)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(video_bytes)
            job.state = JobState.COMPLETED
            job.output_path = str(output_path)
        except Exception as exc:
            job.state = JobState.FAILED
            job.error = str(exc)
        return job

    def generate_from_image(
        self, image_path: Path, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"hf_i2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=config.model_id or self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            client = self._client()
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            video_bytes = client.image_to_video(
                image_path.read_bytes(), prompt=full_prompt, model=job.model_id
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(video_bytes)
            job.state = JobState.COMPLETED
            job.output_path = str(output_path)
        except Exception as exc:
            job.state = JobState.FAILED
            job.error = str(exc)
        return job

    def get_job_status(self, job_id: str) -> VideoGenerationJob:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id}")
        return self._jobs[job_id]

    def download_result(self, job_id: str, output_path: Path) -> Path:
        job = self.get_job_status(job_id)
        if job.state != JobState.COMPLETED or not job.output_path:
            raise RuntimeError(f"Job {job_id} is not completed (state={job.state})")
        return Path(job.output_path)
