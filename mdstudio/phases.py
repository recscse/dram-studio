"""The 9 production phases. Each phase reads the drama's saved files, calls Groq (or builds deterministically),
validates the result, and writes the next file. Review mode = stop after every phase; auto mode = chain them."""
import json
import re
from string import Template

from common import ROOT, load_config, log
from story_engine.llm_provider import generate

from . import flow_pack as fp
from .models import (Bible, ConceptPack, ContinuityUpdate, EpisodePlan, EpisodeStory, Outfit, QCResult,
                     SceneBreakdown, StoryArchitecture)
from .store import Drama

PROMPTS = ROOT / "prompts" / "studio"
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


# ---------------------------------------------------------------- helpers
def scfg():
    cfg = load_config()
    s = {"scenes": 10, "sec_min": 6, "sec_max": 8, "duration": 80, "words_per_sec": 2.2,
         "characters": [3, 6], "resolution": "720p", **cfg.get("studio", {})}
    return cfg, s


def tpl(name, **kv):
    master = (PROMPTS / "master.txt").read_text(encoding="utf-8")
    body = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
    kv.setdefault("feedback", "")
    if kv["feedback"]:
        kv["feedback"] = f"\nCREATOR REVISION REQUEST (apply exactly, keep everything else):\n{kv['feedback']}\n"
    return Template(body).safe_substitute(master=master, **kv)


def js(obj, **kw):
    data = obj.model_dump(**kw) if hasattr(obj, "model_dump") else obj
    return json.dumps(data, ensure_ascii=False, indent=1)


def need(d: Drama, key: str, hint: str):
    if not d.has(key):
        raise SystemExit(f"Missing {key}. First run: python studio.py {hint}")


def ledger(d: Drama) -> dict:
    return d.read("ledger") or {"episodes": [], "cliffhangers": [], "handoff": None}


# ---------------------------------------------------------------- Phase 1
def phase1_concept(d: Drama, feedback=""):
    cfg, _ = scfg()
    used = [json.loads((p / "01_concept.json").read_text(encoding="utf-8"))["premise"][:120]
            for p in d.root.parent.glob("*") if p.is_dir() and p != d.root and (p / "01_concept.json").exists()]
    pack = generate(tpl("p1_concept", idea=d.state()["idea"], used="; ".join(used) or "(none)",
                        feedback=feedback), ConceptPack, cfg["llm"], temperature=0.9)
    d.write("concept", pack)
    d.set_state(last_phase=1)
    return pack


# ---------------------------------------------------------------- Phase 2
def _check_bible(b: Bible, smin, smax):
    p = []
    ids = [c.character_id for c in b.characters]
    if len(set(ids)) != len(ids):
        p.append("character_id values must be unique")
    if not (smin <= len(ids) <= smax):
        p.append(f"need {smin}-{smax} characters, got {len(ids)}")
    for c in b.characters:
        if not re.fullmatch(r"[A-Z]+", c.character_id):
            p.append(f"character_id '{c.character_id}' must be plain UPPER CASE letters")
        for o in c.outfits:
            if not o.outfit_id.startswith(c.character_id + "_OUTFIT_"):
                p.append(f"outfit_id '{o.outfit_id}' must start with {c.character_id}_OUTFIT_")
    roles = " ".join(c.role.lower() for c in b.characters)
    for r in ("hero", "heroine", "antagonist"):
        if r not in roles:
            p.append(f"missing a {r}")
    lids = {x.location_id for x in b.locations}
    for r in b.relationships:
        for x in (r.a, r.b):
            if x not in ids:
                p.append(f"relationship uses unknown id '{x}'")
    st = {s.character_id for s in b.status}
    if st != set(ids):
        p.append(f"status must cover exactly these ids: {ids}")
    for s in b.status:
        if s.character_id in ids and s.current_outfit not in {o.outfit_id for o in fp.char(b, s.character_id).outfits}:
            p.append(f"status.current_outfit '{s.current_outfit}' is not an outfit of {s.character_id}")
    if not lids:
        p.append("no locations")
    return p


def phase2_bible(d: Drama, pick: int | None = None, feedback=""):
    cfg, s = scfg()
    need(d, "concept", 'new "<idea>"')
    st = d.state()
    if pick is not None:
        st = d.set_state(title_pick=pick)
    pack = d.read("concept", ConceptPack)
    t = pack.titles[int(st.get("title_pick", 1)) - 1]
    smin, smax = s["characters"]
    bible = generate(
        tpl("p2_bible", title=f"{t.title_hi} ({t.title_en}) - {t.genre}: {t.hook}", concept=js(pack),
            idea=st["idea"], format=f"{s['scenes']} scenes x {s['sec_min']}-{s['sec_max']}s vertical 9:16 "
            f"micro-drama, about {s['duration']}s per episode, unlimited episodes",
            min_chars=smin, max_chars=smax, feedback=feedback),
        Bible, cfg["llm"], lambda b: _check_bible(b, smin, smax), temperature=0.8)
    d.write("bible", bible)
    d.set_state(last_phase=2)
    return bible


# ---------------------------------------------------------------- Phase 3
def phase3_arcs(d: Drama, feedback=""):
    cfg, _ = scfg()
    need(d, "bible", "pick <n>")
    arcs = generate(tpl("p3_arcs", bible=js(d.read("bible")), feedback=feedback), StoryArchitecture,
                    cfg["llm"], temperature=0.8)
    d.write("arcs", arcs)
    d.set_state(last_phase=3)
    return arcs


# ---------------------------------------------------------------- Phase 4
def phase4_plan(d: Drama, start: int, end: int, feedback=""):
    cfg, _ = scfg()
    need(d, "arcs", "arcs")
    bible = d.read("bible", Bible)
    arcs = d.read("arcs", StoryArchitecture)
    plan = d.read("plan") or {"episodes": []}
    ids = {c.character_id for c in bible.characters}
    arc_ids = {a.arc_id for a in arcs.arcs}
    want = list(range(start, end + 1))

    def check(p: EpisodePlan):
        e = []
        if [x.episode for x in p.episodes] != want:
            e.append(f"episodes must be numbered exactly {want}")
        for x in p.episodes:
            e += [f"ep{x.episode}: unknown character '{c}'" for c in x.characters if c not in ids]
            if x.arc_id not in arc_ids:
                e.append(f"ep{x.episode}: arc_id must be one of {sorted(arc_ids)}")
        return e

    lg = ledger(d)
    new = generate(tpl("p4_plan", bible=js(bible), arcs=js(arcs),
                       ledger=js({"episodes": lg["episodes"][-8:], "handoff": lg["handoff"]}),
                       existing=js([e for e in plan["episodes"] if e["episode"] not in want][-6:]),
                       start=start, end=end, feedback=feedback),
                   EpisodePlan, cfg["llm"], check, temperature=0.8)
    keep = [e for e in plan["episodes"] if e["episode"] not in want]
    plan["episodes"] = sorted(keep + [e.model_dump() for e in new.episodes], key=lambda e: e["episode"])
    d.write("plan", plan)
    d.set_state(last_phase=4, last_plan=[start, end])
    return new


# ---------------------------------------------------------------- Phase 5
def next_episode_number(d: Drama) -> int:
    return len(ledger(d)["episodes"]) + 1


def _story_check(e: EpisodeStory, bible: Bible, n: int, max_words: int):
    ids = {c.character_id for c in bible.characters}
    lids = {x.location_id for x in bible.locations}
    p = [f"unknown character '{c}'" for c in e.characters if c not in ids]
    p += [f"unknown location '{x}'" for x in e.locations if x not in lids]
    p += [f"dialogue speaker '{ln.speaker}' unknown" for ln in e.dialogues if ln.speaker not in ids]
    p += [f"dialogue must be Devanagari: '{ln.line_hi[:30]}'" for ln in e.dialogues if not DEVANAGARI.search(ln.line_hi)]
    if e.episode != n:
        p.append(f"episode must be {n}")
    words = sum(len(ln.line_hi.split()) for ln in e.dialogues)
    if words > max_words * 1.15:
        p.append(f"too much dialogue: {words} words, max {max_words}")
    for cc in e.costume_changes:
        if cc.character_id not in ids:
            p.append(f"costume change for unknown '{cc.character_id}'")
    return p


def phase5_story(d: Drama, n: int | None = None, feedback="", qc=False):
    cfg, s = scfg()
    need(d, "arcs", "arcs")
    n = n or next_episode_number(d)
    plan = d.read("plan") or {"episodes": []}
    if not any(e["episode"] == n for e in plan["episodes"]):
        log(f"Phase 4: episode {n} not planned yet -> planning episodes {n}-{n + 2}")
        phase4_plan(d, n, n + 2)
        plan = d.read("plan")
    pe = next(e for e in plan["episodes"] if e["episode"] == n)
    bible = d.read("bible", Bible)
    arcs = d.read("arcs", StoryArchitecture)
    lg = ledger(d)
    max_words = int(s["duration"] * s["words_per_sec"])
    handoff = js(lg["handoff"]) if lg["handoff"] else "(this is episode 1 - open cold on the hook)"
    fb = feedback
    for attempt in range(3):
        story = generate(
            tpl("p5_story", episode=n, bible=js(bible), arcs=js([a for a in arcs.arcs if a.status != "completed"]),
                plan=js(pe), history=js([{"ep": e["episode"], "summary": e["summary"]} for e in lg["episodes"]][-10:]),
                handoff=handoff, duration=s["duration"], scenes=s["scenes"], sec_min=s["sec_min"],
                sec_max=s["sec_max"], max_words=max_words, feedback=fb),
            EpisodeStory, cfg["llm"], lambda e: _story_check(e, bible, n, max_words), temperature=0.85)
        if not qc:
            break
        r = generate(Template((PROMPTS / "qc_story.txt").read_text(encoding="utf-8")).safe_substitute(
            duration=s["duration"], bible=js(bible), handoff=handoff, story=js(story)),
            QCResult, cfg["llm"], temperature=0.2)
        if r.passed:
            log("QC: story passed")
            break
        log(f"QC: story failed ({attempt + 1}/3): {'; '.join(r.problems)[:300]}")
        fb = (feedback + "\nFix these quality problems: " + "; ".join(r.problems)).strip()
    else:
        raise SystemExit("QC failed 3 times - stopping so you can review. Use: python studio.py revise \"...\"")
    d.ep_write(n, "05_story.json", story)
    md = [f"# {bible.identity.title} - Episode {n}: {story.title}", "",
          f"**Arc:** {story.arc_id} | **Duration:** ~{story.duration_sec}s | **Characters:** {', '.join(story.characters)}"
          f" | **Locations:** {', '.join(story.locations)}", "", f"## Opening Hook\n{story.opening_hook}", "",
          f"## Story\n{story.story_hi}", "", f"## Major Dramatic Moment\n{story.major_dramatic_moment}", "",
          f"## Ending\n{story.ending}", "", "## Dialogues"]
    md += [f"- **{fp.char(bible, ln.speaker).name_native}**: {ln.line_hi}" for ln in story.dialogues]
    md += ["", f"**YouTube title:** {story.youtube_title}"]
    (d.ep_dir(n) / "05_story.md").write_text("\n".join(md), encoding="utf-8")
    d.set_state(last_phase=5, current_episode=n)
    return story


# ---------------------------------------------------------------- Phase 6
def phase6_sheets(d: Drama, n: int):
    story = d.ep_read(n, "05_story.json", EpisodeStory)
    if not story:
        raise SystemExit(f"Episode {n} story missing. Run: python studio.py episode {n}")
    bible = d.read("bible", Bible)
    changed = False
    for cc in story.costume_changes:  # costume continuity: register new outfit + switch status
        c = fp.char(bible, cc.character_id)
        if cc.outfit_id not in {o.outfit_id for o in c.outfits}:
            c.outfits.append(Outfit(outfit_id=cc.outfit_id, description=cc.description,
                                    accessories=cc.accessories, from_episode=n, reason=cc.reason))
            changed = True
        for st in bible.status:
            if st.character_id == cc.character_id:
                st.current_outfit = cc.outfit_id
    if changed or story.costume_changes:
        d.write("bible", bible)
    txt, todo = fp.build_sheets_txt(d, bible, n, story.characters, story.locations)
    (d.ep_dir(n) / "06_sheets.txt").write_text(txt, encoding="utf-8")
    d.set_state(last_phase=6, current_episode=n)
    return todo


# ---------------------------------------------------------------- Phase 7
def phase7_scenes(d: Drama, n: int, feedback=""):
    cfg, s = scfg()
    story = d.ep_read(n, "05_story.json", EpisodeStory)
    if not story:
        raise SystemExit(f"Episode {n} story missing. Run: python studio.py episode {n}")
    bible = d.read("bible", Bible)
    ids = {c.character_id for c in bible.characters}
    lids = {x.location_id for x in bible.locations}

    def check(b: SceneBreakdown):
        p = []
        if [x.scene for x in b.scenes] != list(range(1, s["scenes"] + 1)):
            p.append(f"need exactly scenes 1..{s['scenes']}")
        if sum(x.duration for x in b.scenes) > s["duration"] + 2:
            p.append(f"total duration over {s['duration']}s")
        for x in b.scenes:
            if not (s["sec_min"] <= x.duration <= s["sec_max"]):
                p.append(f"scene {x.scene}: duration must be {s['sec_min']}-{s['sec_max']}")
            if not (1 <= len(x.characters) <= 3):
                p.append(f"scene {x.scene}: 1-3 visible characters")
            p += [f"scene {x.scene}: unknown character '{c}'" for c in x.characters if c not in ids]
            if x.location_id not in lids:
                p.append(f"scene {x.scene}: unknown location '{x.location_id}'")
            for ln in x.dialogue:
                if ln.speaker not in x.characters:
                    p.append(f"scene {x.scene}: speaker {ln.speaker} must be visible in the scene")
                if DEVANAGARI.search(ln.line_roman):
                    p.append(f"scene {x.scene}: line_roman must use Latin letters only")
            words = sum(len(ln.line_roman.split()) for ln in x.dialogue)
            if words > x.duration * s["words_per_sec"] * 1.25:
                p.append(f"scene {x.scene}: {words} words is too much for {x.duration}s - split or shorten")
        return p

    cast = "\n".join(f"- {c}: {fp.identity_line(bible, c)}" for c in story.characters)
    locs = "\n".join(f"- {x.location_id}: {x.name} - {x.visual}" for x in bible.locations if x.location_id in story.locations)
    br = generate(tpl("p7_scenes", episode=n, story=js(story), cast=cast, locations=locs, scenes=s["scenes"],
                      sec_min=s["sec_min"], sec_max=s["sec_max"], duration=s["duration"], feedback=feedback),
                  SceneBreakdown, cfg["llm"], check, temperature=0.6)
    d.ep_write(n, "07_scenes.json", br)
    d.set_state(last_phase=7, current_episode=n)
    return br


# ---------------------------------------------------------------- Phase 8
def phase8_prompts(d: Drama, n: int):
    from common import OUTPUT
    _, s = scfg()
    br = d.ep_read(n, "07_scenes.json", SceneBreakdown)
    if not br:
        raise SystemExit(f"Scene breakdown missing. Run: python studio.py scenes {n}")
    bible = d.read("bible", Bible)
    story = d.ep_read(n, "05_story.json", EpisodeStory)
    clips = d.clips_dir(n)
    out = [f"{bible.identity.title} ({bible.identity.title_en}) - EPISODE {n}: {story.title}",
           "GOOGLE FLOW - Ingredients to Video | 9:16 | " + s["resolution"] + " | 8s",
           f"Reference images folder: {d.sheets}", f"Save each clip as: {clips}\\scene_XX.mp4", "=" * 78, ""]
    pack = {"drama": d.id, "episode": n, "title": story.title, "scenes": []}
    for sc in br.scenes:
        refs = fp.scene_refs(d, bible, sc)
        sec = min(int(sc.duration), 8)
        prompt = fp.video_prompt(bible, sc, sec, s["resolution"])
        ref_txt = " + ".join(f"{stem}{'' if p else ' (MISSING)'}" for stem, _, p in refs)
        out += [f"SCENE {sc.scene} - VIDEO PROMPT", f"ATTACH: [{ref_txt}]", f"SAVE AS: scene_{sc.scene:02d}.mp4",
                "```", prompt, "```", ""]
        pack["scenes"].append({"scene": sc.scene, "seconds": sec, "prompt": prompt, "mood": sc.mood,
                               "refs": [str(p) if p else stem for stem, _, p in refs],
                               "dialogue_hi": [ln.line_hi for ln in sc.dialogue],
                               "clip": str(clips / f"scene_{sc.scene:02d}.mp4")})
    out.append(f"All {len(br.scenes)} scene prompts for Episode {n} are complete.")
    txt = "\n".join(out)
    (d.ep_dir(n) / "08_prompts.txt").write_text(txt, encoding="utf-8")
    (d.ep_dir(n) / "flow_production_pack.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    copy = OUTPUT / f"{d.id}_episode_{n}_flow_prompts.txt"
    copy.write_text(txt, encoding="utf-8")
    d.set_state(last_phase=8, current_episode=n)
    missing = sorted({stem for x in br.scenes for stem, _, p in fp.scene_refs(d, bible, x) if not p})
    return copy, missing


# ---------------------------------------------------------------- Phase 9
def phase9_continuity(d: Drama, n: int):
    cfg, _ = scfg()
    bible = d.read("bible", Bible)
    arcs = d.read("arcs", StoryArchitecture)
    story = d.ep_read(n, "05_story.json", EpisodeStory)
    br = d.ep_read(n, "07_scenes.json", SceneBreakdown)
    lg = ledger(d)
    if any(e["episode"] == n for e in lg["episodes"]):
        raise SystemExit(f"Episode {n} is already in the continuity ledger.")
    ids = {c.character_id for c in bible.characters}

    def check(u: ContinuityUpdate):
        p = []
        if {x.character_id for x in u.status} != ids:
            p.append(f"status must cover exactly {sorted(ids)}")
        for x in u.status:
            if x.character_id in ids and x.current_outfit not in {o.outfit_id for o in fp.char(bible, x.character_id).outfits}:
                p.append(f"{x.character_id}.current_outfit must be one of their outfit_ids")
        if u.record.episode != n:
            p.append(f"record.episode must be {n}")
        return p

    u = generate(tpl("p9_continuity", episode=n,
                     state=js({"status": [x.model_dump() for x in bible.status],
                               "relationships": [x.model_dump() for x in bible.relationships],
                               "secrets": [x.model_dump() for x in bible.secrets]}),
                     arcs=js(arcs.arcs and [a.model_dump() for a in arcs.arcs]),
                     handoff=js(lg["handoff"]) if lg["handoff"] else "(none - episode 1)",
                     story=js(story), scenes=js(br) if br else "(no breakdown)"),
                 ContinuityUpdate, cfg["llm"], check, temperature=0.3)
    bible.status, bible.relationships, bible.secrets = u.status, u.relationships, u.secrets
    arcs.arcs = u.arcs
    d.write("bible", bible)
    d.write("arcs", arcs)
    lg["episodes"].append(u.record.model_dump())
    lg["cliffhangers"].append(u.cliffhanger.model_dump())
    lg["handoff"] = u.handoff.model_dump()
    d.write("ledger", lg)
    d.ep_write(n, "09_continuity_update.json", u)
    d.set_state(last_phase=9, current_episode=n)
    return u
