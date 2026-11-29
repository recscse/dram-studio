"""Director: picks genre / series and delegates writing to the story engine.

Nothing creative is hard-coded here: genres, cast, locations and arc come from
studio_config.json + the LLM, and are persisted per series under series/.
"""
import json

from common import ROOT, load_config, log
from story_engine import series_engine

STATE_FILE = ROOT / "series_state.json"
DEFAULT_STATE = {
    "video_number": 1,
    "genre_index": 0,
    "used_topics": [],
    "series_id": None,
    "episode_in_season": 1,
}


def _genres(cfg):
    rotation = cfg["genre_rotation"]
    specs = cfg["genres"]
    missing = [g for g in rotation if g not in specs]
    if missing:
        raise ValueError(f"studio_config.json: genre_rotation ids missing from 'genres': {missing}")
    return [{"id": g, **specs[g]} for g in rotation]


def get_genre_spec(state, cfg=None):
    genres = _genres(cfg or load_config())
    return genres[int(state.get("genre_index", 0)) % len(genres)]


def load_state():
    if STATE_FILE.exists():
        st = {**DEFAULT_STATE, **json.loads(STATE_FILE.read_text(encoding="utf-8"))}
        st["video_number"] = int(st.get("video_number", 1))
        st["genre_index"] = int(st.get("genre_index", 0))
        st["episode_in_season"] = int(st.get("episode_in_season", 1))
        return st
    save_state(DEFAULT_STATE)
    return dict(DEFAULT_STATE)


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _series_mode(cfg):
    return cfg.get("story_mode", "series") == "series"


def write_screenplay(state):
    """Return a render-ready screenplay dict. Raises if every LLM provider fails (no fake fallback story)."""
    cfg = load_config()
    genre = get_genre_spec(state, cfg)
    if not _series_mode(cfg):
        log(f"Director: standalone '{genre['id']}' story")
        return series_engine.write_standalone(state, cfg, genre)
    if not state.get("series_id"):
        state["series_id"] = series_engine.create_series(state, cfg, genre)
        state["episode_in_season"] = 1
        save_state(state)
    return series_engine.write_episode(state, cfg, genre)


def advance_series(state, screenplay):
    cfg = load_config()
    topic = str(screenplay.get("series_title") if _series_mode(cfg) else screenplay.get("topic") or "").strip()
    used = list(state.get("used_topics") or [])
    if topic and topic not in used:
        used.append(topic)
    state["used_topics"] = used[-50:]
    state["video_number"] = int(state.get("video_number", 1)) + 1

    if _series_mode(cfg) and state.get("series_id"):
        series_engine.update_memory(state, cfg, screenplay)
        state["episode_in_season"] = int(state["episode_in_season"]) + 1
        if state["episode_in_season"] > int(cfg["episodes_per_season"]):
            log(f"Director: season of '{screenplay['series_title']}' complete.")
            state["series_id"] = None
            state["episode_in_season"] = 1
            state["genre_index"] = (int(state.get("genre_index", 0)) + 1) % len(cfg["genre_rotation"])
    else:
        state["genre_index"] = (int(state.get("genre_index", 0)) + 1) % len(cfg["genre_rotation"])
    save_state(state)
    log(f"Director: next video #{state['video_number']} "
        f"(series={state.get('series_id')}, ep={state['episode_in_season']}, genre={get_genre_spec(state, cfg)['id']})")
    return state
