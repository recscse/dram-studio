"""Per-drama folder layout and state. Every drama lives in dramas/<drama_id>/ and never touches another."""
import json
from pathlib import Path

from common import ROOT, slugify

DRAMAS = ROOT / "dramas"
ACTIVE = DRAMAS / "_active.txt"

FILES = {
    "concept": "01_concept.json",
    "bible": "02_bible.json",
    "arcs": "03_arcs.json",
    "plan": "04_episode_plan.json",
    "ledger": "09_continuity.json",
    "state": "state.json",
}


class Drama:
    def __init__(self, drama_id: str):
        self.id = drama_id
        self.root = DRAMAS / drama_id
        self.sheets = self.root / "sheets"

    # ---------------------------------------------------------- creation / lookup
    @classmethod
    def create(cls, idea: str) -> "Drama":
        DRAMAS.mkdir(exist_ok=True)
        base = slugify(idea, 30) or "drama"
        did, n = base, 2
        while (DRAMAS / did).exists():
            did, n = f"{base}_{n}", n + 1
        d = cls(did)
        d.root.mkdir(parents=True)
        d.sheets.mkdir()
        d.save_state({"idea": idea, "mode": "review", "last_phase": None, "current_episode": 0})
        d.activate()
        return d

    @classmethod
    def load(cls, drama_id: str | None = None) -> "Drama":
        if not drama_id:
            if not ACTIVE.exists():
                raise SystemExit("No active drama. Run: python studio.py new \"<your story idea>\"")
            drama_id = ACTIVE.read_text(encoding="utf-8").strip()
        d = cls(drama_id)
        if not d.root.exists():
            raise SystemExit(f"Drama '{drama_id}' not found. Run: python studio.py list")
        return d

    @staticmethod
    def all_ids():
        return sorted(p.name for p in DRAMAS.glob("*") if p.is_dir()) if DRAMAS.exists() else []

    def activate(self):
        DRAMAS.mkdir(exist_ok=True)
        ACTIVE.write_text(self.id, encoding="utf-8")

    # ---------------------------------------------------------- json helpers
    def path(self, key: str) -> Path:
        return self.root / FILES[key]

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def read(self, key: str, model=None):
        p = self.path(key)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return model.model_validate(data) if model else data

    def write(self, key: str, obj):
        data = obj.model_dump() if hasattr(obj, "model_dump") else obj
        self.path(key).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def state(self) -> dict:
        return json.loads(self.path("state").read_text(encoding="utf-8"))

    def save_state(self, st: dict):
        self.path("state").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    def set_state(self, **kv):
        st = self.state()
        st.update(kv)
        self.save_state(st)
        return st

    # ---------------------------------------------------------- episode folders
    def ep_dir(self, n: int) -> Path:
        p = self.root / "episodes" / f"ep_{n:03d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def clips_dir(self, n: int) -> Path:
        p = self.ep_dir(n) / "clips"
        p.mkdir(exist_ok=True)
        return p

    def ep_read(self, n: int, name: str, model=None):
        p = self.ep_dir(n) / name
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return model.model_validate(data) if model else data

    def ep_write(self, n: int, name: str, obj):
        data = obj.model_dump() if hasattr(obj, "model_dump") else obj
        (self.ep_dir(n) / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
