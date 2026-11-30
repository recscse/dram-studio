"""Phase 6 + Phase 8: deterministic prompt builders (no LLM), so every prompt repeats the bible word for word.

Reference image naming inside dramas/<id>/sheets/ :
  <OUTFIT_ID>.png      character sheet in that outfit, e.g. ARJUN_OUTFIT_01.png  (any of png/jpg/jpeg/webp)
  <LOCATION_ID>_1.png  location angle 1 (main reference), _2.._4 = other angles
"""
from pathlib import Path

from .models import Bible, Character, Location, Scene

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")

SHEET_STYLE = (
    "Ultra-realistic Indian human, photorealistic live-action character, full-body character turnaround sheet, "
    "natural human anatomy, consistent facial identity, consistent hairstyle, consistent skin tone, consistent body "
    "proportions, consistent costume, clean off-white studio background, professional studio lighting, highly "
    "detailed natural skin texture, realistic eyes, 8K quality, production-ready character reference sheet."
)
VIDEO_STYLE = (
    "Ultra-realistic Indian humans, photorealistic live-action Indian drama, natural skin texture, realistic facial "
    "expressions, authentic Indian environment, cinematic Indian OTT drama cinematography, professional lighting, "
    "realistic body movements, natural eye contact, detailed environment, premium cinematic color grading, "
    "vertical 9:16 aspect ratio, high-quality production."
)
VIDEO_RESTRICT = (
    "No narration, no voice-over, no background music, no subtitles, no captions, no on-screen text, no watermark, "
    "no logos, no distorted hands, no extra fingers, no duplicated characters, no costume change, no identity "
    "change, no random background people, no unrealistic movement. Only the visible characters speak."
)


def find_ref(sheets: Path, stem: str):
    for ext in IMG_EXT:
        p = sheets / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def outfit_of(bible: Bible, cid: str, outfit_id: str | None = None):
    ch = char(bible, cid)
    if not outfit_id:
        st = next((s for s in bible.status if s.character_id == cid), None)
        outfit_id = st.current_outfit if st else None
    return next((o for o in ch.outfits if o.outfit_id == outfit_id), ch.outfits[0])


def char(bible: Bible, cid: str) -> Character:
    return next(c for c in bible.characters if c.character_id == cid)


def loc(bible: Bible, lid: str) -> Location:
    return next(x for x in bible.locations if x.location_id == lid)


def identity_line(bible: Bible, cid: str) -> str:
    c, o = char(bible, cid), outfit_of(bible, cid)
    return (f"{c.name} ({c.age}-year-old Indian {'man' if c.gender == 'male' else 'woman'}): {c.look}; "
            f"{c.height_build}. Wearing {o.description}" + (f"; {o.accessories}." if o.accessories else "."))


# ---------------------------------------------------------------- Phase 6
def portrait_prompt(bible: Bible, cid: str) -> str:
    c, o = char(bible, cid), outfit_of(bible, cid)
    return (f"Professional cinematic portrait of {c.name}, a {c.age}-year-old Indian "
            f"{'man' if c.gender == 'male' else 'woman'}, {c.occupation}. {c.look}. {c.height_build}. "
            f"Wearing {o.description}; {o.accessories}. Natural {c.personality.split(',')[0].strip().lower()} "
            "expression, soft key light, shallow depth of field, photorealistic live-action, natural skin texture, "
            "realistic eyes, 9:16 vertical, 8K.")


def sheet_prompt(bible: Bible, cid: str) -> str:
    c, o = char(bible, cid), outfit_of(bible, cid)
    return f"""Create a highly detailed, professional cinematic CHARACTER REFERENCE SHEET for the fictional character below,
laid out like an Indian film production continuity board. Use the description as the ONLY source of truth; do not
redesign, beautify or modify the character.

LAYOUT
TOP: full-body turnaround - front view, three-quarter front view, exact left side profile, exact right side profile,
back view (hairstyle, clothing, accessories visible), plus one natural walking pose.
MIDDLE: mid-shot front (waist up), mid-shot three-quarter, close-up front (facial identity), close-up side profile.
LOWER: expression sheet - neutral, genuine smile, sad/heartbroken, crying with tears, angry/furious, shocked,
fearful, suspicious, teary-eyed, determined/confident, smirking, laughing.
SIDE: personal props as product-style references ({c.props}); costume details - front, back, fabric texture,
colours, jewellery, footwear.
Every view shows exactly the same person: same face, hairstyle, skin tone, body proportions, costume and accessories.
No extra characters, no random accessories, no text overlapping the character, no cropped full-body views.

CHARACTER INFORMATION
Character Name: {c.name}
Character Age: {c.age}
Gender: {c.gender}
Physical Appearance: {c.look}. {c.height_build}.
Personality: {c.personality}
Profession / Social Status: {c.occupation}; {c.social_status}
Clothing / Costume ({o.outfit_id}): {o.description}
Accessories: {o.accessories}
Character-Related Props: {c.props}
Special Identifying Features: see Physical Appearance (keep the distinctive mark identical in every view).

STYLE: {SHEET_STYLE} High-end Indian OTT drama production quality, sharp focus, clean aligned layout."""


ANGLES = [
    "wide establishing view from the main entrance",
    "reverse angle looking back toward the entrance",
    "medium view of the key dramatic area where characters stand and talk",
    "detail view of the important props and textures",
]


def location_prompts(bible: Bible, lid: str):
    x = loc(bible, lid)
    base = (f"{x.name}, {x.place}, {x.interior_exterior}. {x.architecture}. {x.visual}. Lighting: {x.lighting}. "
            f"Props: {x.props}. Empty set, no people, photorealistic authentic Indian location, cinematic "
            "production design reference, natural textures, vertical 9:16, 8K.")
    return [f"{lid}_{i + 1}: {a} - {base}" for i, a in enumerate(ANGLES)]


def face_anchor(d, bible: Bible, cid: str):
    """Earliest existing portrait of this character (any outfit) - keeps the face when the costume changes."""
    for o in char(bible, cid).outfits:
        p = find_ref(d.sheets, f"{o.outfit_id}_portrait")
        if p:
            return p
    return None


def build_sheets_txt(d, bible: Bible, ep: int, char_ids, loc_ids):
    lines = [f"PHASE 6 - CHARACTER & LOCATION SHEETS  ({bible.identity.title} / Episode {ep})",
             f"Save each generated image into: {d.sheets}",
             "Automatic: python studio.py images   (Gemini image API)   |   Manual: follow the steps below.",
             "=" * 78, ""]
    todo = []
    for cid in char_ids:
        o = outfit_of(bible, cid)
        have = find_ref(d.sheets, o.outfit_id)
        portrait = find_ref(d.sheets, f"{o.outfit_id}_portrait")
        anchor = face_anchor(d, bible, cid)
        step1 = (f"STEP 1 - PORTRAIT  [{'DONE: ' + portrait.name if portrait else 'TODO -> save as ' + o.outfit_id + '_portrait.png'}]"
                 + (f"\n  Attach {anchor.name} as the face reference (same person, new costume)."
                    if anchor and not portrait else "\n  Regenerate until you like the face. This face is permanent."))
        lines += [f"### {char(bible, cid).name} - {o.outfit_id}", "", step1, portrait_prompt(bible, cid), "",
                  f"STEP 2 - FULL CHARACTER SHEET  [{'DONE: ' + have.name if have else 'TODO -> save as ' + o.outfit_id + '.png'}]",
                  f"  ATTACH {o.outfit_id}_portrait.png as the Reference Image, then paste:",
                  sheet_prompt(bible, cid).replace("Special Identifying Features:",
                                                   "Reference Image: attached portrait - primary identity, do not alter.\n"
                                                   "Special Identifying Features:"),
                  "", "-" * 78, ""]
        if not portrait:
            todo.append(f"{o.outfit_id}_portrait.png")
        if not have:
            todo.append(f"{o.outfit_id}.png")
    for lid in loc_ids:
        have = find_ref(d.sheets, f"{lid}_1")
        lines += [f"### LOCATION {loc(bible, lid).name}  "
                  f"[{'DONE' if have else 'TODO -> save angle images as ' + lid + '_1.png .. _4.png'}]",
                  f"  Make _1 first, then attach {lid}_1.png when making _2.._4 so the room stays the same.", ""]
        lines += location_prompts(bible, lid) + ["", "-" * 78, ""]
        if not have:
            todo.append(f"{lid}_1.png")
    return "\n".join(lines), todo


# ---------------------------------------------------------------- Phase 8
def scene_refs(d, bible: Bible, sc: Scene):
    """Location + up to 2 characters (speakers first). Flow / Veo accept max 3 reference images."""
    order = [ln.speaker for ln in sc.dialogue] + list(sc.characters)
    chars = list(dict.fromkeys(c for c in order if c in sc.characters))[:2]
    refs = [(f"{sc.location_id}_1", "location")] + [(outfit_of(bible, c).outfit_id, c) for c in chars]
    return [(stem, what, find_ref(d.sheets, stem)) for stem, what in refs]


def video_prompt(bible: Bible, sc: Scene, sec: int, res: str) -> str:
    x = loc(bible, sc.location_id)
    people = "\n".join(f"- {identity_line(bible, c)}" for c in sc.characters)
    if sc.dialogue:
        talk = "\n".join(
            f'{char(bible, ln.speaker).name}' + (f' -> {char(bible, ln.to).name}' if ln.to in
                                                {c.character_id for c in bible.characters} else '')
            + f': "{ln.line_roman}"' for ln in sc.dialogue)
        talk = ("Spoken dialogue (natural Hindi speech, lip-synced, spoken in this order, emotional delivery):\n"
                + talk)
    else:
        talk = "No dialogue in this scene - silent reaction beat, expressions and breathing only."
    return f"""Scene {sc.scene} | {sec} seconds | 9:16 vertical | {res}
Characters:
{people}
Location: {x.name}, {x.place} ({x.interior_exterior}) - {x.visual}. {sc.time_of_day}.
Positions: {sc.positions}
Action: {sc.action}
Expressions & body language: {sc.emotion}
Camera: {sc.camera_shot}; movement: {sc.camera_movement}.
Lighting: {sc.lighting}. Continuity: {sc.continuity}
{talk}
Style: {VIDEO_STYLE}
Restrictions: {VIDEO_RESTRICT}"""
