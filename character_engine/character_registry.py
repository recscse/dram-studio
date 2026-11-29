"""Persistent character registry with Pydantic validation."""
import json
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class CharacterAppearance(BaseModel):
    age: str = "young adult"
    hair: str = "short black hair"
    clothing: str = "casual jacket and trousers"
    eyes: str = "dark brown"
    body: str = "average build"
    facial_features: str = "expressive eyes, natural skin texture"


class CharacterProfile(BaseModel):
    character_id: str
    name: str
    appearance: CharacterAppearance = Field(default_factory=CharacterAppearance)
    voice_profile: str = "hi-IN-MadhurNeural"
    personality: str = "determined"
    visual_style: str = "cinematic_3d_animation"
    reference_images: List[str] = Field(default_factory=list)
    expression_references: Dict[str, str] = Field(default_factory=dict)

    def to_prompt_fragment(self) -> str:
        a = self.appearance
        return (
            f"{self.name} ({a.age}, {a.hair}, {a.eyes} eyes, "
            f"{a.facial_features}, wearing {a.clothing}, {a.body})"
        )


class CharacterRegistry:
    """JSON-backed persistent registry of characters and their reference images."""

    def __init__(self, registry_path: Path):
        self.registry_path = registry_path
        self._characters: Dict[str, CharacterProfile] = {}
        self.load()

    def load(self) -> None:
        if self.registry_path.exists():
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            self._characters = {
                cid: CharacterProfile.model_validate(data)
                for cid, data in raw.items()
            }

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {cid: prof.model_dump() for cid, prof in self._characters.items()}
        self.registry_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def register(self, profile: CharacterProfile) -> CharacterProfile:
        self._characters[profile.character_id] = profile
        self.save()
        return profile

    def get(self, character_id: str) -> Optional[CharacterProfile]:
        return self._characters.get(character_id)

    def list_all(self) -> List[CharacterProfile]:
        return list(self._characters.values())
