"""LTX-Video / LTX-2 local/Colab diffusers provider."""
import uuid
from pathlib import Path
from typing import Dict

from video_generation.base import (
    JobState,
    VideoGenerationConfig,
    VideoGenerationJob,
    VideoGenerationProvider,
)


class LTXVideoProvider(VideoGenerationProvider):
    """Runs Lightricks/LTX-Video (or LTX-2) via diffusers on CUDA GPU."""

    name = "ltx"

    def __init__(self, model_id: str = "Lightricks/LTX-Video"):
        self.model_id = model_id
        self._jobs: Dict[str, VideoGenerationJob] = {}
        self._i2v_pipe = None
        self._t2v_pipe = None

    def _get_i2v_pipe(self):
        if self._i2v_pipe is None:
            import torch
            from diffusers import LTXImageToVideoPipeline

            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            pipe = LTXImageToVideoPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_tiling()
            self._i2v_pipe = pipe
        return self._i2v_pipe

    def _get_t2v_pipe(self):
        if self._t2v_pipe is None:
            import torch
            from diffusers import LTXPipeline

            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            pipe = LTXPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_tiling()
            self._t2v_pipe = pipe
        return self._t2v_pipe

    @staticmethod
    def _frame_count(duration_s: float, fps: int) -> int:
        # LTX requires 8k + 1 frames
        raw = int(round(duration_s * fps))
        return min(121, max(49, ((raw - 1) // 8) * 8 + 1))

    def generate_from_text(
        self, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        job_id = f"ltx_t2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            import torch
            from diffusers.utils import export_to_video

            pipe = self._get_t2v_pipe()
            num_frames = self._frame_count(config.duration_seconds, config.fps)
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            gen = torch.Generator("cpu").manual_seed(config.seed)
            frames = pipe(
                prompt=full_prompt,
                negative_prompt=config.negative_prompt,
                width=config.width,
                height=config.height,
                num_frames=num_frames,
                num_inference_steps=config.num_inference_steps,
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
        job_id = f"ltx_i2v_{uuid.uuid4().hex[:8]}"
        job = VideoGenerationJob(
            job_id=job_id, provider=self.name, model_id=self.model_id, state=JobState.RUNNING
        )
        self._jobs[job_id] = job
        try:
            import torch
            from diffusers.utils import export_to_video
            from PIL import Image

            pipe = self._get_i2v_pipe()
            init_im = Image.open(image_path).convert("RGB").resize(
                (config.width, config.height), Image.Resampling.LANCZOS
            )
            num_frames = self._frame_count(config.duration_seconds, config.fps)
            full_prompt = f"{config.motion_prompt}, {prompt}".strip(", ")
            gen = torch.Generator("cpu").manual_seed(config.seed)
            frames = pipe(
                image=init_im,
                prompt=full_prompt,
                negative_prompt=config.negative_prompt,
                width=config.width,
                height=config.height,
                num_frames=num_frames,
                num_inference_steps=config.num_inference_steps,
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
