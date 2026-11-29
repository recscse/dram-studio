"""Shared helpers: paths, env, config, logging, FFmpeg, retry."""
import functools
import json
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

OUTPUT = ROOT / "output"
WORK = ROOT / "work"
TEMP = ROOT / "temp"
MUSIC = ROOT / "assets" / "music"
CONFIG_FILE = ROOT / "studio_config.json"

for d in (OUTPUT, WORK, TEMP, MUSIC):
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_CONFIG = {
    "mode": "auto_rotate",
    "format": "short",
    "language": "hindi",
    "visual_style": "live_action",
    "episodes_per_season": 15,
    "aspect_ratio": "9:16",
    "upload_privacy": "public",
    "genre_rotation": [
        "thriller",
        "family_drama",
        "horror_folklore",
        "mythology",
        "informative_facts",
        "short_movie",
    ],
}


def slugify(text, max_len=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "")).strip("_").lower()
    return (s[:max_len].strip("_")) or "story"


def load_config():
    if CONFIG_FILE.exists():
        cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        for k, v in DEFAULT_CONFIG.items():
            cfg.setdefault(k, v)
        return cfg
    CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
    return dict(DEFAULT_CONFIG)


def get_dimensions(cfg=None):
    cfg = cfg or load_config()
    if str(cfg.get("aspect_ratio", "9:16")).strip() == "16:9":
        return 1920, 1080, 1344, 768
    return 1080, 1920, 768, 1344


W, H, FRAME_W, FRAME_H = get_dimensions()
FPS = 30


def log(msg):
    import sys
    if hasattr(sys.stdout, "reconfigure") and (sys.stdout.encoding or "").lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@functools.lru_cache(maxsize=1)
def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg(args, timeout=900):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd[:12])}...\n{r.stderr[-2000:]}")
    return r


def probe_streams(path):
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stderr


def probe_duration(path):
    """Duration in seconds, parsed from ffmpeg's banner (no ffprobe needed)."""
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", probe_streams(path))
    if not m:
        raise RuntimeError(f"cannot read duration of {path}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def retry(tries=3, delay=3, backoff=2, label="call"):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            d = delay
            for i in range(1, tries + 1):
                try:
                    return fn(*a, **kw)
                except Exception as e:  # noqa: BLE001
                    if i == tries:
                        raise
                    log(f"  ! {label} failed ({type(e).__name__}: {str(e)[:150]}), retry {i}/{tries - 1} in {d}s")
                    time.sleep(d)
                    d *= backoff
        return wrapper
    return deco
