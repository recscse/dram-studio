"""Wan 2.1 local/Colab diffusers provider."""
import uuid
from pathlib import Path
from typing import Dict

from video_generation.base import (
    JobState,
    VideoGenerationConfig,
    VideoGenerationJob,
    VideoGenerationProvider,
)


class Wan21Provider(VideoGenerationProvider):
    """Runs Wan-AI/Wan2.1 (1.3B T2V or 14B I2V) via diffusers."""

    name = "wan21"

    def __init__(self, model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"):
        self.model_id = model_id
        self._jobs: Dict[str, VideoGenerationJob] = {}
        self._pipe = None

    def _load_pipe(self, i2v: bool):
        if self._pipe is None:
            import torch
            from diffusers import WanImageToVideoPipeline, WanPipeline

            cls = WanImageToVideoPipeline if i2v else WanPipeline
            pipe = cls.from_pretrained(self.model_id, torch_dtype=torch.bfloat16)
            pipe.enable_model_cpu_offload()
            self._pipe = pipe
        return self._pipe

    def generate_from_text(
        self, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"wan21_t2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            import torch
            from diffusers.utils import export_to_video

            pipe = self._load_pipe(i2v=False)
            num_frames = min(81, max(17, int(round(config.duration_seconds * config.fps))))
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            gen = torch.Generator("cpu").manual_seed(config.seed)
            frames = pipe(
                prompt=full_prompt,
                negative_prompt=config.negative_prompt,
                width=config.width,
                height=config.height,
                num_frames=num_frames,
                guidance_scale=config.guidance_scale,
                generator=gen,
            ).frames[0]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(output_path), fps=config.fps)
            job.state = JobState.COMPLETED
            job.output_path = str(output_path)
        except Exception as exc:
            job.state = JobState.FAILED
            job.error = str(exc)
        return job

    def generate_from_image(
        self, image_path: Path, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"wan21_i2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            import torch
            from diffusers.utils import export_to_video
            from PIL import Image

            pipe = self._load_pipe(i2v=True)
            init_im = Image.open(image_path).convert("RGB").resize(
                (config.width, config.height), Image.Resampling.LANCZOS
            )
            num_frames = min(81, max(17, int(round(config.duration_seconds * config.fps))))
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            gen = torch.Generator("cpu").manual_seed(config.seed)
            frames = pipe(
                image=init_im,
                prompt=full_prompt,
                negative_prompt=config.negative_prompt,
                num_frames=num_frames,
                guidance_scale=config.guidance_scale,
                generator=gen,
            ).frames[0]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(output_path), fps=config.fps)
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
