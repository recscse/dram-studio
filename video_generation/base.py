"""Base abstractions for video generation providers and jobs."""
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class JobState(str, Enum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class VideoGenerationConfig(BaseModel):
    model_id: str = "Lightricks/LTX-Video"
    width: int = 512
    height: int = 896
    fps: int = 24
    duration_seconds: float = 5.0
    seed: int = 42
    motion_prompt: str = ""
    negative_prompt: str = (
        "static image, slideshow, frozen frame, blurry, distorted face, "
        "extra fingers, watermark, text"
    )
    num_inference_steps: int = 28
    guidance_scale: float = 3.5
    extra_params: Dict[str, Any] = Field(default_factory=dict)


class VideoGenerationJob(BaseModel):
    job_id: str
    provider: str
    model_id: str
    state: JobState = JobState.PENDING
    output_path: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VideoGenerationProvider(ABC):
    """Abstract base class for all video generation backends."""

    name: str = "base"

    @abstractmethod
    def generate_from_text(
        self, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        """Generate a video clip from a text prompt."""

    @abstractmethod
    def generate_from_image(
        self, image_path: Path, prompt: str, config: VideoGenerationConfig, output_path: Path
    ) -> VideoGenerationJob:
        """Generate a video clip conditioned on an input reference image."""

    @abstractmethod
    def get_job_status(self, job_id: str) -> VideoGenerationJob:
        """Return current status of a submitted job."""

    @abstractmethod
    def download_result(self, job_id: str, output_path: Path) -> Path:
        """Download or copy the completed video artifact to output_path."""
