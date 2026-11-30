"""Data models for the 9-phase micro-drama workflow (one set of files per drama)."""
from typing import List, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- Phase 1
class TitleOption(BaseModel):
    title_hi: str = Field(description="series title in Hindi (Devanagari)")
    title_en: str = Field(description="same title in Roman/English letters")
    genre: str
    hook: str = Field(description="one-line hook, Hindi")
    main_conflict: str = Field(description="Hindi")
    audience_appeal: str = Field(description="Hindi")


class ConceptPack(BaseModel):
    titles: List[TitleOption] = Field(min_length=10, max_length=10)
    premise: str = Field(description="Hindi")
    emotional_theme: str
    unique_selling_point: str
    primary_audience: str
    visual_tone: str


# ---------------------------------------------------------------- Phase 2
class SeriesIdentity(BaseModel):
    title: str
    title_en: str
    genre: str
    subgenres: List[str]
    setting: str
    premise: str
    central_conflict: str
    emotional_theme: str
    visual_identity: str
    tone: str
    audience: str
    episode_format: str


class Outfit(BaseModel):
    outfit_id: str = Field(description="CHARID_OUTFIT_01 style id")
    description: str = Field(description="English: exact garments, colours, fabric, footwear")
    accessories: str = Field(description="English: jewellery, watch, glasses etc.")
    from_episode: int = 1
    reason: str = ""


class Character(BaseModel):
    character_id: str = Field(description="first name in UPPER CASE, e.g. ARJUN")
    name: str
    name_native: str = Field(description="name in Devanagari")
    gender: Literal["male", "female"]
    age: int
    role: str = Field(description="hero | heroine | antagonist | supporting")
    occupation: str
    family_background: str
    social_status: str
    look: str = Field(description="English, FIXED: skin tone, face shape, eyes, nose, lips, hair style+colour, facial hair, one distinctive mark. No clothing.")
    height_build: str = Field(description="English: height and body proportions")
    personality: str
    strengths: str
    weaknesses: str
    motivation: str
    fears: str
    secrets: str
    goals: str
    voice_style: str = Field(description="how they talk: vocabulary, tone, pace")
    arc: str
    props: str = Field(description="English: signature personal props")
    outfits: List[Outfit] = Field(min_length=1)


class Location(BaseModel):
    location_id: str = Field(description="UPPER_SNAKE id")
    name: str
    place: str = Field(description="city or village")
    interior_exterior: Literal["interior", "exterior"]
    architecture: str
    visual: str = Field(description="English: layout, wall colours, doors, windows, furniture")
    lighting: str
    props: str
    significance: str
    characters: List[str]


class Relationship(BaseModel):
    a: str
    b: str
    relation: str = Field(description="e.g. husband-wife, saas-bahu, enemies")
    status: str
    reason: str


class Secret(BaseModel):
    secret_id: str = Field(description="SECRET_01 style id")
    what: str
    who_knows: List[str]
    who_unaware: List[str]
    who_suspects: List[str] = Field(default_factory=list)
    planned_reveal: str = Field(description="approximate episode or condition")
    revealed: bool = False
    consequences: str


class CharacterStatus(BaseModel):
    character_id: str
    alive: bool = True
    present: bool = True
    location: str
    emotional_state: str
    relationship_status: str
    occupation: str
    knowledge: str
    objective: str
    physical_condition: str = "normal"
    current_outfit: str = Field(description="outfit_id currently worn")


class Bible(BaseModel):
    identity: SeriesIdentity
    characters: List[Character] = Field(min_length=3)
    locations: List[Location] = Field(min_length=2)
    relationships: List[Relationship] = Field(min_length=1)
    secrets: List[Secret] = Field(min_length=1)
    status: List[CharacterStatus] = Field(min_length=3)


# ---------------------------------------------------------------- Phase 3
class Arc(BaseModel):
    arc_id: str = Field(description="ARC_1 style id")
    title: str
    summary: str
    status: Literal["planned", "active", "completed"]
    estimated_episodes: str = Field(description="flexible, e.g. '8-12'")


class MainArc(BaseModel):
    central_conflict: str
    protagonist_goal: str
    antagonist_goal: str
    emotional_journey: str
    family_conflicts: str
    relationship_developments: str
    long_term_consequences: str
    possible_revelations: List[str]
    potential_resolution: str


class StoryArchitecture(BaseModel):
    main_arc: MainArc
    arcs: List[Arc] = Field(min_length=3)
    approved_canon: List[str]
    planned_events: List[str]
    future_ideas: List[str]
    unresolved_questions: List[str]


# ---------------------------------------------------------------- Phase 4
class PlannedEpisode(BaseModel):
    episode: int
    title: str
    arc_id: str
    logline: str
    opening_hook: str
    main_conflict: str
    emotional_development: str
    key_events: List[str]
    characters: List[str]
    major_revelation: str
    cliffhanger: str
    next_connection: str


class EpisodePlan(BaseModel):
    episodes: List[PlannedEpisode] = Field(min_length=1)


# ---------------------------------------------------------------- Phase 5
class DialogueLine(BaseModel):
    speaker: str = Field(description="character_id")
    to: str = Field(default="", description="character_id spoken to")
    line_hi: str = Field(description="Hindi in Devanagari")


class CostumeChange(BaseModel):
    character_id: str
    outfit_id: str
    description: str
    accessories: str = ""
    reason: str


class EpisodeStory(BaseModel):
    episode: int
    title: str
    arc_id: str
    duration_sec: int
    characters: List[str]
    locations: List[str]
    opening_hook: str = Field(description="Hindi")
    story_hi: str = Field(description="complete episode story in Hindi (Devanagari), scene by scene")
    major_dramatic_moment: str
    ending: str = Field(description="cliffhanger / twist, Hindi")
    dialogues: List[DialogueLine] = Field(min_length=6)
    costume_changes: List[CostumeChange] = Field(default_factory=list)
    youtube_title: str = Field(description="Hindi+English hook title under 90 chars")
    youtube_description: str
    pinned_comment_question: str


# ---------------------------------------------------------------- Phase 7
class SceneLine(BaseModel):
    speaker: str
    to: str = ""
    line_hi: str = Field(description="approved Devanagari dialogue")
    line_roman: str = Field(description="the same line in Roman Hindi (Latin letters only)")


class Scene(BaseModel):
    scene: int
    duration: int
    characters: List[str] = Field(description="character_ids visible, max 3")
    location_id: str
    time_of_day: str
    purpose: str
    action: str = Field(description="English: what happens on screen")
    positions: str = Field(description="English: where each character stands/sits")
    dialogue: List[SceneLine] = Field(default_factory=list)
    camera_shot: str = Field(description="framing + angle")
    camera_movement: str
    emotion: str = Field(description="English: facial expressions and body language")
    lighting: str
    mood: Literal["suspense", "emotional", "twist", "action"]
    continuity: str = Field(description="costume / props / time continuity notes")


class SceneBreakdown(BaseModel):
    scenes: List[Scene]


# ---------------------------------------------------------------- Phase 9
class EpisodeRecord(BaseModel):
    episode: int
    title: str
    summary: str
    important_events: List[str]
    revelations: List[str]
    ending_cliffhanger: str
    characters: List[str]
    new_characters: List[str] = Field(default_factory=list)
    new_locations: List[str] = Field(default_factory=list)
    costume_changes: List[str] = Field(default_factory=list)
    important_props: List[str] = Field(default_factory=list)


class CliffhangerTracker(BaseModel):
    previous: str
    resolved: bool
    how: str
    new: str
    audience_expects: str


class Handoff(BaseModel):
    last_situation: str
    last_scene: str
    character_positions: List[str]
    active_conflicts: List[str]
    unresolved_questions: List[str]
    pending_secrets: List[str]
    must_continue: List[str]
    opening_opportunity: str


class ContinuityUpdate(BaseModel):
    record: EpisodeRecord
    status: List[CharacterStatus]
    relationships: List[Relationship]
    secrets: List[Secret]
    arcs: List[Arc]
    cliffhanger: CliffhangerTracker
    handoff: Handoff


class QCResult(BaseModel):
    passed: bool
    problems: List[str] = Field(default_factory=list)
