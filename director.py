"""Multi-genre standalone story & screenplay engine (12-shot 60-75s self-contained stories)."""
import json
import os
import re

from common import ROOT, load_config, log, retry

STATE_FILE = ROOT / "series_state.json"
GROQ_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b")
SHOT_COUNT = 12
VALID_EMOTIONS = ("angry", "shocked", "crying", "whisper", "sarcastic", "calm", "tense")
VALID_SPEAKERS = ("HERO", "HEROINE")

GENRES = [
    {
        "id": "psychological_thriller",
        "brief": "gripping Indian psychological thriller with a shocking final twist",
        "visual_style": "raw 35mm live-action cinema, natural skin texture, moody night lighting",
        "image_model": "flux-realism",
    },
    {
        "id": "animated_moral_story",
        "brief": "heartwarming yet suspenseful 3D animated moral story with a powerful life lesson",
        "visual_style": "rich 3D stylized cinematic animation, expressive characters, warm Pixar-like lighting",
        "image_model": "flux",
    },
    {
        "id": "untold_mystery_facts",
        "brief": "fascinating untold real-world mystery & historical fact story with a mind-blowing reveal",
        "visual_style": "atmospheric documentary realism, dramatic shadows, cinematic wide & close-up shots",
        "image_model": "flux-realism",
    },
    {
        "id": "supernatural_folklore",
        "brief": "chilling Indian supernatural folklore & haunted legend with a hauntingly complete ending",
        "visual_style": "eerie Indian neo-noir mist, lantern light, dramatic suspense",
        "image_model": "flux-realism",
    },
]

_BANNED_RE = re.compile(
    r"\b(?:hyperrealistic|8k\s*render|8k|octane(?:\s*render)?|unreal\s*engine|airbrushed|glossy)\b[,\s]*",
    re.IGNORECASE,
)

DEFAULT_STATE = {
    "video_number": 1,
    "genre_index": 0,
    "used_topics": [],
}


def get_genre_spec(state):
    idx = int(state.get("genre_index", 0)) % len(GENRES)
    return GENRES[idx]


def cine_suffix(genre_spec, cfg=None):
    cfg = cfg or load_config()
    orient = "16:9 widescreen" if str(cfg.get("aspect_ratio", "9:16")).strip() == "16:9" else "9:16 vertical"
    return f"{genre_spec['visual_style']}, {orient}, no text, no signs, no watermarks"


def load_state():
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return {
            "video_number": int(st.get("video_number", st.get("episode_number", 1))),
            "genre_index": int(st.get("genre_index", 0)) % len(GENRES),
            "used_topics": list(st.get("used_topics", [])),
        }
    save_state(DEFAULT_STATE)
    return dict(DEFAULT_STATE)


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _prompt(state, cfg, genre_spec):
    used = state.get("used_topics") or []
    used_str = ", ".join(used[-15:]) if used else "None yet"
    cine = cine_suffix(genre_spec, cfg)
    return f"""You are a master Indian storyteller & filmmaker creating a COMPLETE, self-contained 60-to-75-second standalone short video.
Video #{state['video_number']} | Genre: {genre_spec['id']} ({genre_spec['brief']}).
Visual style: {genre_spec['visual_style']}.
Previously used topics (DO NOT repeat any of these): {used_str}

STRICT STORY & EDITING RULES:
1. COMPLETE STANDALONE STORY: Must have a clear beginning (hook in Shot 1), build-up (Shots 2-9), and a clear, logical, emotionally gripping ending (Shots 10-12) — NO vague philosophical endings, NO cliffhangers, NO "Subscribe for Episode 2".
2. 100% ACTING DIALOGUE (0% NARRATOR): Every single shot MUST be direct spoken dialogue between "HERO" and "HEROINE" ONLY. NEVER use "NARRATOR". NEVER repeat any dialogue line across shots.
3. 12 CINEMATIC SHOTS: Write EXACTLY {SHOT_COUNT} shots totaling ~60-75 seconds (5 to 6 seconds per shot; 10-14 natural spoken words per shot in crisp Devanagari Hindi with natural English Hinglish words).
4. LOCKED SINGLE LOCATION & CHARACTERS: Lock ONE single room/set description in `scene_location` (e.g., "dimly lit Lucknow apartment bedroom at night with warm bedside lamp and wooden door") — NEVER jump to city skylines or outdoor locations mid-scene. Keep the exact same face, hair, and outfit description for HERO and HEROINE in every `visual_prompt`. Every `visual_prompt` MUST be in English and end with: "{cine}".
5. EXPLICIT MOTION PROMPT: Every shot MUST include an explicit 1-sentence "motion_prompt" for AI video generation (for closeup_dialogue shots, keep character facing mostly toward camera with natural blinking and subtle head nods).

Return ONLY a JSON object with keys:
"topic": short 3-6 word English topic summary (for deduplication),
"series_title": catchy Hindi/Hinglish story title,
"scene_location": consistent setting description used across the story,
"shots": array of {SHOT_COUNT} objects each with:
  "shot_id" (1-{SHOT_COUNT}),
  "speaker" ("HERO"|"HEROINE"),
  "emotion" ("angry"|"shocked"|"crying"|"whisper"|"sarcastic"|"calm"|"tense"),
  "dialogue" (natural spoken Hindi/Hinglish line, 10-14 words),
  "shot_type" ("closeup_dialogue"|"wide_action"),
  "mood" ("suspense"|"emotional"|"twist"),
  "visual_prompt" (concise English frame description ending with "{cine}"),
  "motion_prompt" (explicit 1-sentence motion description),
"youtube_title" (catchy, under 90 chars, include #shorts for 9:16),
"youtube_description" (3-4 lines with hashtags),
"pinned_comment_question" (engaging audience question about the story's twist/lesson).
"""


@retry(tries=3, delay=4, label="Groq screenplay")
def _groq(state, cfg, genre_spec):
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    last = None
    for model in GROQ_MODELS:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "You are an Indian short-film director outputting strict JSON only. "
                        "Every video is a complete 12-shot standalone story with beginning, build-up, and ending."
                    )},
                    {"role": "user", "content": _prompt(state, cfg, genre_spec)},
                ],
                response_format={"type": "json_object"},
                temperature=0.9,
                max_tokens=6500,
            )
            data = _validate(json.loads(resp.choices[0].message.content), state, cfg, genre_spec)
            log(f"Director: {SHOT_COUNT}-shot standalone '{genre_spec['id']}' screenplay generated via {model}")
            return data
        except Exception as e:  # noqa: BLE001
            log(f"  ! {model} failed ({type(e).__name__}: {str(e)[:120]})")
            last = e
    raise last


def _validate(data, state, cfg, genre_spec):
    cfg = cfg or load_config()
    cine = cine_suffix(genre_spec, cfg)
    shots = data.get("shots") or []
    if len(shots) < SHOT_COUNT:
        raise ValueError(f"screenplay has {len(shots)} shots, need {SHOT_COUNT}")
    shots = shots[:SHOT_COUNT]
    scene_loc = _BANNED_RE.sub("", str(data.get("scene_location") or "cinematic Indian setting")).strip(" ,.")
    data["scene_location"] = scene_loc
    data["genre"] = genre_spec["id"]
    data["image_model"] = genre_spec["image_model"]
    data.setdefault("series_title", f"Kahani #{state['video_number']}")
    data.setdefault("topic", data["series_title"])

    for i, s in enumerate(shots, 1):
        s["shot_id"] = i
        sp = str(s.get("speaker", "NARRATOR")).upper()
        if sp not in VALID_SPEAKERS:
            sp = "NARRATOR"
        s["speaker"] = sp
        em = str(s.get("emotion", "tense")).lower()
        if em not in VALID_EMOTIONS:
            em = "shocked" if s.get("mood") == "twist" else ("crying" if s.get("mood") == "emotional" else "tense")
        s["emotion"] = em
        if s.get("shot_type") not in ("closeup_dialogue", "wide_action"):
            s["shot_type"] = "closeup_dialogue"
        if s.get("mood") not in ("suspense", "emotional", "twist"):
            s["mood"] = "suspense"
        vp = _BANNED_RE.sub("", str(s.get("visual_prompt", ""))).strip(" ,.")
        if "no text, no signs, no watermarks" not in vp.lower():
            vp = vp.rstrip(". ,") + ", " + cine
        s["visual_prompt"] = vp
        mp = _BANNED_RE.sub("", str(s.get("motion_prompt", ""))).strip()
        if not mp:
            mp = "Smooth cinematic camera push-in, natural subtle character movement, atmospheric lighting."
        s["motion_prompt"] = mp
        if not str(s.get("dialogue", "")).strip():
            raise ValueError(f"shot {i} has empty dialogue")
    data["shots"] = shots
    if str(cfg.get("aspect_ratio", "9:16")).strip() != "16:9":
        if "#shorts" not in str(data.get("youtube_title", "")).lower():
            data["youtube_title"] = str(data.get("youtube_title") or data["series_title"])[:85] + " #shorts"
    for k in ("youtube_description", "pinned_comment_question"):
        data.setdefault(k, "")
    return data


def _offline_screenplay(state, cfg, genre_spec):
    """12-shot standalone fallback so the pipeline works without GROQ_API_KEY."""
    cine = cine_suffix(genre_spec, cfg)
    loc = "misty old Indian railway platform at midnight with warm lantern glow"
    lines = [
        ("NARRATOR", "tense", "wide_action", "suspense",
         "रात के बारह बजे जब आखिरी ट्रेन गुज़री, स्टेशन पर सिर्फ़ दो अजनबी खड़े थे।",
         f"Wide shot of an empty {loc}, two silhouettes standing apart",
         "Slow atmospheric push-in through drifting mist and warm lantern light."),
        ("HERO", "tense", "closeup_dialogue", "suspense",
         "क्या आपने भी अभी उस खाली डिब्बे में किसी की आवाज़ सुनी थी?",
         f"Young Indian man in a dark jacket looking around nervously at {loc}",
         "Subtle handheld camera tremble, man glancing toward the dark tracks."),
        ("HEROINE", "whisper", "closeup_dialogue", "suspense",
         "हाँ, लेकिन बाहर मत देखो... यहाँ कुछ ऐसा है जो दिखता नहीं।",
         f"Young Indian woman in a shawl whispering with wide eyes at {loc}",
         "Slow zoom-in on her worried face, mist drifting past."),
        ("NARRATOR", "calm", "wide_action", "suspense",
         "दोनों ने एक-दूसरे की तरफ़ देखा, और तभी स्टेशन की घड़ी उल्टी चलने लगी।",
         f"Close-up of an antique station clock with hands spinning backward at {loc}",
         "Dramatic slow pan across the clock face with flickering shadows."),
        ("HERO", "shocked", "closeup_dialogue", "twist",
         "एक मिनट... ये घड़ी तो उन्नीस सौ सतासी में बंद हो चुकी थी!",
         f"The young Indian man staring up in disbelief at {loc}",
         "Quick push-in on his stunned expression under warm light."),
        ("HEROINE", "crying", "closeup_dialogue", "emotional",
         "मैं तीस साल से हर रात इसी ट्रेन का इंतज़ार कर रही हूँ।",
         f"The young Indian woman with a single tear under soft light at {loc}",
         "Gentle dolly-in as mist swirls around her shoulders."),
        ("NARRATOR", "tense", "wide_action", "suspense",
         "अचानक दूर से एक पुरानी भाप वाली ट्रेन की सीटी सुनाई देने लगी।",
         f"Headlight beam of an approaching vintage train cutting through fog at {loc}",
         "Dynamic tracking shot as bright golden headlight pierces the fog."),
        ("HERO", "angry", "closeup_dialogue", "suspense",
         "तुम कौन हो? और इस बंद स्टेशन पर मुझे किसने बुलाया?",
         f"The young Indian man stepping back in fear and anger at {loc}",
         "Handheld orbit around him as steam fills the air."),
        ("HEROINE", "calm", "closeup_dialogue", "emotional",
         "तुम्हारे हाथ में जो टिकट है, उस पर आज की तारीख़ नहीं लिखी है।",
         f"Close-up of a weathered vintage paper ticket held in trembling hands at {loc}",
         "Slow focus pull onto the old ticket."),
        ("NARRATOR", "shocked", "closeup_dialogue", "twist",
         "जब उसने अपनी जेब से टिकट निकाला, तो उस पर उसका ही नाम लिखा था।",
         f"The young Indian man looking down in utter shock at {loc}",
         "Rapid zoom-in on his pale face illuminated by train light."),
        ("HEROINE", "whisper", "wide_action", "twist",
         "अलविदा... अगली सदी में फिर किसी मोड़ पर मुलाक़ात होगी।",
         f"The woman fading gently into the glowing train mist at {loc}",
         "Slow pull-back as she dissolves into the warm fog."),
        ("NARRATOR", "calm", "wide_action", "twist",
         "सुबह जब स्टेशन खुला, तो वहाँ न कोई ट्रेन थी और न ही कोई निशान।",
         f"Quiet empty {loc} at dawn with golden sunlight breaking through mist",
         "Peaceful wide crane-up shot over the empty sunlit platform."),
    ]
    shots = [
        {"shot_id": i, "speaker": sp, "emotion": em, "shot_type": st, "mood": md, "dialogue": dl,
         "visual_prompt": f"{vp}, {cine}", "motion_prompt": mp}
        for i, (sp, em, st, md, dl, vp, mp) in enumerate(lines, 1)
    ]
    return {
        "topic": "Midnight Ghost Train Ticket",
        "series_title": "Aakhiri Platform",
        "genre": genre_spec["id"],
        "image_model": genre_spec["image_model"],
        "scene_location": loc,
        "shots": shots,
        "youtube_title": "Raat 12 Baje Aakhiri Platform Ka Raaz | Complete Story #shorts",
        "youtube_description": "Ek aakhiri train aur ek bhayanak sach... Poori kahani dekhein!\n#shorts #hindistory #thriller",
        "pinned_comment_question": "Aapko is kahani ka ending kaisa laga? Comment mein batayein!",
    }


def write_screenplay(state):
    cfg = load_config()
    genre_spec = get_genre_spec(state)
    if os.environ.get("GROQ_API_KEY"):
        try:
            log(f"Director: requesting {SHOT_COUNT}-shot '{genre_spec['id']}' screenplay from Groq...")
            return _groq(state, cfg, genre_spec)
        except Exception as e:  # noqa: BLE001
            log(f"Director: Groq failed ({e}); using offline screenplay.")
    else:
        log("Director: GROQ_API_KEY not set; using offline screenplay.")
    return _offline_screenplay(state, cfg, genre_spec)


def advance_series(state, screenplay):
    topic = str(screenplay.get("topic") or screenplay.get("series_title") or f"Story #{state['video_number']}").strip()
    used = list(state.get("used_topics") or [])
    if topic and topic not in used:
        used.append(topic)
    state["used_topics"] = used[-50:]
    state["video_number"] = int(state.get("video_number", 1)) + 1
    state["genre_index"] = (int(state.get("genre_index", 0)) + 1) % len(GENRES)
    save_state(state)
    next_g = get_genre_spec(state)["id"]
    log(f"Director: advanced to Video #{state['video_number']} (next genre: {next_g}).")
    return state
