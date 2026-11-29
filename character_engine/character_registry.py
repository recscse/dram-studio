"""Persistent character registry: the single source of truth for each character's identity."""
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class CharacterProfile(BaseModel):
    character_id: str
    name: str
    role: str = "supporting"
    gender: str = "male"
    age: str = ""
    look: str = ""
    locked_outfit: str = ""
    personality: str = ""
    voice_profile: str = "hi-IN-MadhurNeural"
    voice_pitch: int = 0
    tts_speaker: str = ""
    seed: int = 0
    reference_images: List[str] = Field(default_factory=list)
    expression_references: Dict[str, str] = Field(default_factory=dict)

    def to_prompt_fragment(self) -> str:
        return f"{self.name}, {self.age} {self.gender}, {self.look}, wearing {self.locked_outfit}"


def stable_seed(*parts: str) -> int:
    """Deterministic seed so a character renders from the same seed in every episode."""
    return int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8], 16)


class CharacterRegistry:
    """JSON-backed registry of characters (one file per series)."""

    def __init__(self, registry_path: Path):
        self.registry_path = Path(registry_path)
        self._characters: Dict[str, CharacterProfile] = {}
        self.load()

    def load(self) -> None:
        if self.registry_path.exists():
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            self._characters = {cid: CharacterProfile.model_validate(d) for cid, d in raw.items()}

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {cid: p.model_dump() for cid, p in self._characters.items()}
        self.registry_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def register(self, profile: CharacterProfile) -> CharacterProfile:
        self._characters[profile.character_id] = profile
        self.save()
        return profile

    def get(self, character_id: str) -> Optional[CharacterProfile]:
        return self._characters.get(character_id)

    def list_all(self) -> List[CharacterProfile]:
        return list(self._characters.values())
