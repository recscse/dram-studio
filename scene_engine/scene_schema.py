"""Pydantic models for structured cinematic scenes and screenplays."""
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class CameraSpec(BaseModel):
    shot_type: str = "medium_close_up"
    movement: str = "slow_dolly_in"


class AudioSpec(BaseModel):
    ambient: str = "rain_metro"
    music: str = "suspense"


class DialogueLine(BaseModel):
    speaker_id: str
    emotion: str = "tense"
    text: str


class SceneSpec(BaseModel):
    scene_id: str
    duration: float = Field(default=5.0, ge=2.0, le=12.0)
    location: str
    characters: List[str] = Field(default_factory=list)
    visual_prompt: str
    motion_prompt: str
    camera: CameraSpec = Field(default_factory=CameraSpec)
    character_actions: List[str] = Field(default_factory=list)
    dialogue: List[DialogueLine] = Field(default_factory=list)
    narration: str = ""
    audio: AudioSpec = Field(default_factory=AudioSpec)
    requires_lipsync: bool = False

    @field_validator("motion_prompt")
    @classmethod
    def motion_prompt_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("motion_prompt must explicitly describe temporal motion")
        return v.strip()


class ScreenplaySpec(BaseModel):
    topic: str
    series_title: str
    scene_location: str
    scenes: List[SceneSpec] = Field(min_length=1)
    youtube_title: str = ""
    youtube_description: str = ""
    pinned_comment_question: str = ""
