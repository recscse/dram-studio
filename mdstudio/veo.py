"""Optional: generate the scene clips directly with Google Veo through the Gemini API (paid, no browser).

Needs: pip install google-genai   and   GEMINI_API_KEY in .env (billing enabled).
Model name lives in studio_config.json -> studio.veo_model (Google renames Veo models; check ai.google.dev).
"""
import json
import os
import time
from pathlib import Path

from common import load_config, log

SOFTEN = (" Keep the performance purely emotional and dramatic: no violence, no weapons, no physical contact "
          "beyond a hand on the shoulder.")


def _client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set in .env (Veo needs a paid Gemini API key).")
    try:
        from google import genai
    except ImportError as e:
        raise SystemExit("Install the SDK first:  pip install google-genai") from e
    return genai.Client(api_key=key)


def _one(client, model, prompt, refs, out: Path, res: str, seconds: int):
    from google.genai import types
    ref_imgs = [types.VideoGenerationReferenceImage(image=types.Image.from_file(location=str(p)),
                                                    reference_type="asset")
                for p in refs if p and Path(p).exists()][:3]
    cfg = types.GenerateVideosConfig(aspect_ratio="9:16", resolution=res, duration_seconds=seconds,
                                     number_of_videos=1, reference_images=ref_imgs or None)
    op = client.models.generate_videos(model=model, prompt=prompt, config=cfg)
    t0 = time.time()
    while not op.done:
        if time.time() - t0 > 900:
            raise RuntimeError("timed out after 15 min")
        time.sleep(10)
        op = client.operations.get(op)
    if getattr(op, "error", None):
        raise RuntimeError(str(op.error))
    vids = getattr(op.response, "generated_videos", None) or []
    if not vids:
        raise RuntimeError("no video returned (likely blocked by safety filter)")
    client.files.download(file=vids[0].video)
    vids[0].video.save(str(out))


def generate_episode(pack_path: Path, only=None):
    s = load_config().get("studio", {})
    model = s.get("veo_model", "veo-3.1-fast-generate-preview")
    res = s.get("resolution", "720p")
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    client = _client()
    for sc in pack["scenes"]:
        out = Path(sc["clip"])
        if (only and sc["scene"] not in only) or out.exists():
            continue
        refs = [r for r in sc["refs"] if Path(r).exists()]
        if len(refs) < len(sc["refs"]):
            log(f"Veo: scene {sc['scene']:02d} missing reference images -> faces may drift")
        for attempt, prompt in enumerate([sc["prompt"], sc["prompt"] + SOFTEN]):
            try:
                log(f"Veo: scene {sc['scene']:02d} generating ({model}, {res}, {sc['seconds']}s, {len(refs)} refs)...")
                _one(client, model, prompt, refs, out, res, int(sc["seconds"]))
                log(f"Veo: scene {sc['scene']:02d} saved -> {out.name}")
                break
            except Exception as e:  # noqa: BLE001
                log(f"Veo: scene {sc['scene']:02d} attempt {attempt + 1} failed: {str(e)[:200]}")
        else:
            raise SystemExit(f"Veo failed for scene {sc['scene']}. Make it in Flow and save as {out}, then re-run build.")
