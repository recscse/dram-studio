"""Optional Google Veo video generation provider (separate from Gemini story LLM)."""
import os
import time
import uuid
from pathlib import Path
from typing import Dict

from video_generation.base import (
    JobState,
    VideoGenerationConfig,
    VideoGenerationJob,
    VideoGenerationProvider,
)


class GoogleVideoProvider(VideoGenerationProvider):
    """Optional Veo provider via google-genai SDK. Fails gracefully if key/quota unavailable."""

    name = "google_veo"

    def __init__(self, model_id: str = "veo-2.0-generate-001"):
        self.model_id = model_id
        self._jobs: Dict[str, VideoGenerationJob] = {}

    def _client(self):
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY / GEMINI_API_KEY is not set; Veo unavailable.")
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai package is not installed.") from exc
        return genai.Client(api_key=api_key)

    def generate_from_text(
        self, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"veo_t2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            client = self._client()
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            op = client.models.generate_videos(model=self.model_id, prompt=full_prompt)
            while not op.done:
                time.sleep(5)
                op = client.operations.get(op)
            if not op.response or not op.response.generated_videos:
                raise RuntimeError("Veo returned no generated videos")
            vid = op.response.generated_videos[0]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            client.files.download(file=vid.video)
            vid.video.save(str(output_path))
            job.state = JobState.COMPLETED
            job.output_path = str(output_path)
        except Exception as exc:
            job.state = JobState.FAILED
            job.error = str(exc)
        return job

    def generate_from_image(
        self, image_path: Path, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"veo_i2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.FAILED,
            error="Image-to-video not enabled in this Veo adapter without verified SDK image type."
        )
        self._jobs[job_id] = job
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
