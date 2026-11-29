"""Pydantic models for the series bible, episode screenplays and series memory."""
from typing import Dict, List, Literal

from pydantic import BaseModel, Field


class CharacterSpec(BaseModel):
    character_id: str = Field(description="UPPER_SNAKE id, e.g. ARJUN")
    name: str
    name_native: str = Field(description="the name written exactly as it appears in dialogue (e.g. Devanagari)")
    role: str = Field(description="protagonist | antagonist | supporting")
    gender: Literal["male", "female"]
    age: str
    look: str = Field(description="fixed face/hair/skin/build description in English, no clothing")
    outfit: str = Field(description="one fixed outfit worn for the whole season")
    personality: str


class LocationSpec(BaseModel):
    location_id: str = Field(description="UPPER_SNAKE id, e.g. OLD_HAVELI_HALL")
    name: str
    description: str = Field(description="concrete visual description of the set in English")


class EpisodeBeat(BaseModel):
    episode: int
    title: str
    beat: str
    cliffhanger: str


class SeriesBible(BaseModel):
    title: str
    genre: str
    logline: str
    world: str
    main_conflict: str
    characters: List[CharacterSpec] = Field(min_length=2)
    locations: List[LocationSpec] = Field(min_length=1)
    episodes: List[EpisodeBeat] = Field(min_length=1)


class ShotSpec(BaseModel):
    shot_id: int
    speaker: str = Field(description="character_id of who speaks")
    characters: List[str] = Field(description="character_ids visible in the shot")
    focus: str = Field(default="", description="character_id the camera is on; differs from speaker for reaction shots")
    location_id: str
    emotion: str
    dialogue: str
    shot_type: Literal["closeup_dialogue", "wide_action"]
    camera_angle: str = Field(description="e.g. close-up, over-the-shoulder, medium two-shot, wide")
    mood: Literal["suspense", "emotional", "twist"]
    visual_prompt: str = Field(description="English: action, framing, expression only (no face/outfit text)")
    motion_prompt: str


class EpisodeScreenplay(BaseModel):
    episode_title: str
    recap_line: str = ""
    shots: List[ShotSpec]
    cliffhanger: str
    youtube_title: str
    youtube_description: str
    pinned_comment_question: str


class StandaloneScreenplay(BaseModel):
    topic: str
    title: str
    characters: List[CharacterSpec] = Field(min_length=1)
    locations: List[LocationSpec] = Field(min_length=1)
    shots: List[ShotSpec]
    youtube_title: str
    youtube_description: str
    pinned_comment_question: str


class SeriesMemory(BaseModel):
    story_so_far: str = ""
    open_threads: List[str] = Field(default_factory=list)
    character_states: Dict[str, str] = Field(default_factory=dict)
