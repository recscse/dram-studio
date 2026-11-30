"""Phase 6 automatic: character portraits -> (you approve the face) -> full sheets, and location angles,
generated with the Gemini image API. Needs GEMINI_API_KEY (billing on) and: pip install google-genai

Order (identity lock):
  1. <OUTFIT>_portrait.png   from the portrait prompt (new outfit of an existing character: old portrait attached)
  2. you check the face      python studio.py approve ARJUN_OUTFIT_01   (or: approve all)
  3. <OUTFIT>.png            full reference sheet, generated WITH the approved portrait attached
  4. <LOC>_1.png             main location angle; _2.._4 are generated with _1 attached
"""
import os
from pathlib import Path

from common import load_config, log

from . import flow_pack as fp
from .models import Bible

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set in .env (image generation needs a Gemini API key with billing).")
    try:
        from google import genai
    except ImportError as e:
        raise SystemExit("Install the SDK first:  pip install google-genai") from e
    return genai.Client(api_key=key)


def _gen(client, prompt: str, refs, out: Path, aspect: str):
    from google.genai import types
    model = load_config().get("studio", {}).get("image_model", "gemini-2.5-flash-image")
    parts = [types.Part.from_bytes(data=Path(r).read_bytes(), mime_type=MIME.get(Path(r).suffix.lower(), "image/png"))
             for r in refs if r]
    parts.append(prompt)
    last = None
    for attempt in range(2):
        try:
            resp = client.models.generate_content(
                model=model, contents=parts,
                config=types.GenerateContentConfig(response_modalities=["IMAGE"],
                                                   image_config=types.ImageConfig(aspect_ratio=aspect)))
            for cand in resp.candidates or []:
                for part in (cand.content.parts if cand.content else []) or []:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        out.write_bytes(part.inline_data.data)
                        log(f"Images: {out.name} saved ({model})")
                        return out
            last = "no image in response (blocked or text-only reply)"
        except Exception as e:  # noqa: BLE001
            last = str(e)[:200]
        log(f"Images: {out.name} attempt {attempt + 1} failed: {last}")
    raise RuntimeError(f"{out.name}: {last}")


def run(d, bible: Bible, char_ids, loc_ids, approved: set, auto_approve=False):
    """Make every missing image whose prerequisites exist. Returns (made, waiting_for_approval, failed)."""
    client = _client()
    made, waiting, failed = [], [], []

    def go(prompt, refs, stem, aspect):
        try:
            _gen(client, prompt, refs, d.sheets / f"{stem}.png", aspect)
            made.append(stem)
        except RuntimeError as e:
            failed.append(str(e))

    for cid in char_ids:
        o = fp.outfit_of(bible, cid)
        pstem = f"{o.outfit_id}_portrait"
        if not fp.find_ref(d.sheets, pstem):
            anchor = fp.face_anchor(d, bible, cid)
            prompt = fp.portrait_prompt(bible, cid)
            if anchor:
                prompt = ("Use the attached photo as the exact face and identity of this person; change only the "
                          "costume. " + prompt)
            go(prompt, [anchor] if anchor else [], pstem, "9:16")
            if auto_approve and fp.find_ref(d.sheets, pstem):
                approved.add(o.outfit_id)
        if fp.find_ref(d.sheets, o.outfit_id):
            continue
        portrait = fp.find_ref(d.sheets, pstem)
        if not portrait:
            continue
        if o.outfit_id not in approved:
            waiting.append(o.outfit_id)
            continue
        sheet = fp.sheet_prompt(bible, cid).replace(
            "Special Identifying Features:",
            "Reference Image: the attached portrait is the primary identity - do not alter the person.\n"
            "Special Identifying Features:")
        go(sheet, [portrait], o.outfit_id, "16:9")

    for lid in loc_ids:
        prompts = [p.split(": ", 1)[1] for p in fp.location_prompts(bible, lid)]
        main = fp.find_ref(d.sheets, f"{lid}_1")
        if not main:
            go(prompts[0], [], f"{lid}_1", "9:16")
            main = fp.find_ref(d.sheets, f"{lid}_1")
        if not main:
            continue
        for i in range(2, 5):
            if not fp.find_ref(d.sheets, f"{lid}_{i}"):
                go("Same exact room/place as the attached image (same layout, walls, furniture, lighting), "
                   "new camera angle: " + prompts[i - 1], [main], f"{lid}_{i}", "9:16")
    return made, waiting, failed
