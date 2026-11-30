"""Indian AI Micro-Drama Studio - 9-phase, unlimited-episode, one folder per drama.

LEVEL A (once per drama)
  python studio.py new "CEO forced to marry a village girl"   Phase 1: 10 title options
  python studio.py pick 3                                       Phase 2: series bible for title 3
  python studio.py arcs                                         Phase 3: long-running arcs
  python studio.py plan 1-5                                     Phase 4: plan episodes 1-5
LEVEL B (per episode; N defaults to the current/next episode)
  python studio.py episode [N|next]       Phase 5: Hindi story + dialogue   -> episodes/ep_NNN/05_story.md
  python studio.py sheets [N]             Phase 6: character/location sheet prompts
  python studio.py images [N]             Phase 6 auto: portraits -> (approve) -> sheets + location angles
  python studio.py approve <OUTFIT_ID|all>  accept a face; next "images" makes its full sheet
  python studio.py redo <IMAGE_STEM>      delete one image (e.g. ARJUN_OUTFIT_01_portrait) and run images again
  python studio.py scenes [N]             Phase 7: scene breakdown
  python studio.py prompts [N]            Phase 8: Flow prompts txt + flow_production_pack.json
  python studio.py build [N] --from-flow  clips/scene_XX.mp4 -> final.mp4 (+ --upload), then Phase 9
  python studio.py build [N] --veo        generate clips with Veo API first, then the same
  python studio.py continuity [N]         Phase 9 only (continuity ledger + next-episode handoff)
OTHER
  python studio.py revise "make Meera angrier"   re-run the last phase with your change
  python studio.py auto [--veo] [--upload]       next episode, phases 5-9, with QC (for n8n / schedule)
  python studio.py list | use <drama_id> | status | recap | secrets | titles
Add --drama <id> to any command to work on a drama that is not the active one.
"""
import argparse
import json
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from mdstudio import phases as ph  # noqa: E402
from mdstudio.models import Bible, ConceptPack, EpisodeStory, SceneBreakdown  # noqa: E402
from mdstudio.store import Drama  # noqa: E402

MOOD_MUSIC = {"suspense": "suspense.mp3", "emotional": "emotional.mp3", "twist": "twist.mp3", "action": "action.mp3"}


def ep_arg(d, v):
    if v in (None, "", "current"):
        cur = d.state().get("current_episode") or 0
        return cur or ph.next_episode_number(d)
    return ph.next_episode_number(d) if v == "next" else int(v)


def show_titles(pack: ConceptPack):
    for i, t in enumerate(pack.titles, 1):
        print(f"\n{i:2d}. {t.title_hi}  ({t.title_en})  [{t.genre}]\n    Hook: {t.hook}\n    Conflict: {t.main_conflict}"
              f"\n    Appeal: {t.audience_appeal}")
    print(f"\nPremise: {pack.premise}\nTheme: {pack.emotional_theme} | USP: {pack.unique_selling_point}"
          f"\nAudience: {pack.primary_audience} | Visual tone: {pack.visual_tone}")
    print("\nकृपया एक title चुनें:  python studio.py pick <number>   (या बदलाव: python studio.py revise \"...\")")


def show_bible(b: Bible):
    i = b.identity
    print(f"\n{i.title} ({i.title_en}) - {i.genre} | {i.setting}\n{i.premise}\n\nCHARACTERS")
    for c in b.characters:
        print(f"  {c.character_id:10s} {c.name} ({c.name_native}), {c.age}, {c.role} - {c.occupation}\n"
              f"             look: {c.look}\n             outfit: {c.outfits[0].outfit_id}: {c.outfits[0].description}")
    print("LOCATIONS")
    for x in b.locations:
        print(f"  {x.location_id}: {x.name} ({x.place})")
    print("RELATIONSHIPS")
    for r in b.relationships:
        print(f"  {r.a} - {r.b}: {r.relation} [{r.status}]")
    print(f"SECRETS: {len(b.secrets)} (python studio.py secrets)")


def run_images(d, n):
    from mdstudio import imagegen
    story = d.ep_read(n, "05_story.json", EpisodeStory)
    if not story:
        raise SystemExit(f"Episode {n} story missing. Run: python studio.py episode {n}")
    ph.phase6_sheets(d, n)  # registers costume changes first
    approved = set(d.state().get("approved_faces", []))
    res = imagegen.run(d, d.read("bible", Bible), story.characters, story.locations, approved)
    ph.phase6_sheets(d, n)  # refresh DONE/TODO marks in 06_sheets.txt
    return res


def build(d, n, args):
    from common import OUTPUT
    from mdstudio import assemble
    pack = d.ep_dir(n) / "flow_production_pack.json"
    if not pack.exists():
        raise SystemExit(f"No prompts pack yet. Run: python studio.py prompts {n}")
    if args.veo:
        from mdstudio import veo
        veo.generate_episode(pack)
    br = d.ep_read(n, "07_scenes.json", SceneBreakdown)
    mood = Counter(s.mood for s in br.scenes).most_common(1)[0][0]
    final = d.ep_dir(n) / "final.mp4"
    assemble.assemble_episode(pack, d.ep_dir(n) / "_work", final, MOOD_MUSIC.get(mood, "emotional.mp3"))
    copy = OUTPUT / f"{d.id}_episode_{n}_final.mp4"
    copy.write_bytes(final.read_bytes())
    print(f"\nFinal video: {final}\nCopy:        {copy}")
    if not any(e["episode"] == n for e in ph.ledger(d)["episodes"]):
        ph.phase9_continuity(d, n)
        print("Phase 9: continuity ledger updated.")
    if args.upload:
        import publisher
        from common import load_config
        story = d.ep_read(n, "05_story.json", EpisodeStory)
        privacy = "private" if args.private else load_config().get("upload_privacy", "public")
        vid = publisher.publish(final, story.model_dump(), f"{d.id}_ep{n}", privacy)
        d.set_state(**{f"youtube_ep{n}": vid})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--drama")
    ap.add_argument("--from-flow", action="store_true")
    ap.add_argument("--veo", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    c = a.cmd.lower()

    if c == "new":
        if not a.arg:
            raise SystemExit('Give your idea: python studio.py new "your story idea"')
        d = Drama.create(a.arg)
        print(f"New drama folder: {d.root}")
        show_titles(ph.phase1_concept(d))
        return
    if c == "list":
        for did in Drama.all_ids():
            dd = Drama(did)
            b = dd.read("bible")
            print(f"  {did:35s} {b['identity']['title'] if b else '(no bible yet)':30s} "
                  f"episodes done: {len(ph.ledger(dd)['episodes'])}")
        return

    d = Drama.load(a.drama or (a.arg if c == "use" else None))
    if c == "use":
        d.activate()
        print(f"Active drama: {d.id}")
    elif c == "titles":
        show_titles(d.read("concept", ConceptPack))
    elif c == "pick":
        b = ph.phase2_bible(d, int(a.arg or 1))
        show_bible(b)
        print("\nSeries Bible तैयार है -> 02_bible.json. सही है तो: python studio.py arcs")
    elif c == "arcs":
        arcs = ph.phase3_arcs(d)
        for x in arcs.arcs:
            print(f"  {x.arc_id} [{x.status}] {x.title} (~{x.estimated_episodes} eps): {x.summary}")
        print("\nStory architecture -> 03_arcs.json. सही है तो: python studio.py plan 1-5")
    elif c == "plan":
        s, _, e = (a.arg or "1-5").partition("-")
        for x in ph.phase4_plan(d, int(s), int(e or s)).episodes:
            print(f"\n  Ep{x.episode}: {x.title} [{x.arc_id}]\n    {x.logline}\n    Cliffhanger: {x.cliffhanger}")
        print("\nEpisode plan -> 04_episode_plan.json. शुरू करें: python studio.py episode next")
    elif c == "episode":
        n = ep_arg(d, a.arg or "next")
        st = ph.phase5_story(d, n)
        print((d.ep_dir(n) / "05_story.md").read_text(encoding="utf-8"))
        print(f"\nEpisode {n} की कहानी तैयार है।\nयदि कहानी, dialogues और ending सही हैं, तो चलाएँ: python studio.py sheets"
              f"\nयदि कोई बदलाव चाहिए: python studio.py revise \"...\"")
        _ = st
    elif c == "sheets":
        n = ep_arg(d, a.arg)
        todo = ph.phase6_sheets(d, n)
        print(f"Sheet prompts -> {d.ep_dir(n) / '06_sheets.txt'}")
        print("Images still needed in sheets/: " + (", ".join(todo) if todo else "none - all references exist"))
        print("Next: python studio.py scenes")
    elif c == "images":
        n = ep_arg(d, a.arg)
        made, waiting, failed = run_images(d, n)
        print(f"Made: {', '.join(made) or 'nothing new'}")
        if failed:
            print("Failed: " + " | ".join(failed))
        if waiting:
            print("\nCheck these faces in " + str(d.sheets) + ":")
            for w in waiting:
                print(f"   {w}_portrait.png")
            print("Like it?   python studio.py approve <OUTFIT_ID>   (or: approve all)\n"
                  "Not good?  python studio.py redo <OUTFIT_ID>_portrait\nThen run: python studio.py images")
        elif not failed:
            print("All reference images ready. Next: python studio.py scenes")
    elif c == "approve":
        story = d.ep_read(ep_arg(d, None), "05_story.json", EpisodeStory)
        bible = d.read("bible", Bible)
        from mdstudio import flow_pack as fp
        ids = ([fp.outfit_of(bible, cid).outfit_id for cid in story.characters] if a.arg in (None, "all")
               else [a.arg])
        ok = set(d.state().get("approved_faces", [])) | {i for i in ids if fp.find_ref(d.sheets, f"{i}_portrait")}
        d.set_state(approved_faces=sorted(ok))
        print(f"Approved faces: {', '.join(sorted(ok))}\nNext: python studio.py images")
    elif c == "redo":
        from mdstudio import flow_pack as fp
        p = fp.find_ref(d.sheets, a.arg or "")
        if not p:
            raise SystemExit(f"No image named {a.arg} in {d.sheets}")
        p.unlink()
        stem = a.arg.removesuffix("_portrait")
        d.set_state(approved_faces=[x for x in d.state().get("approved_faces", []) if x != stem])
        print(f"Deleted {p.name}. Run: python studio.py images")
    elif c == "scenes":
        n = ep_arg(d, a.arg)
        for s in ph.phase7_scenes(d, n).scenes:
            print(f"\nScene {s.scene} ({s.duration}s) @ {s.location_id} | {', '.join(s.characters)} | {s.camera_shot}")
            print(f"  {s.action}")
            for ln in s.dialogue:
                print(f"  {ln.speaker}: {ln.line_hi}")
        print("\nScene Breakdown तैयार है। सही है तो: python studio.py prompts")
    elif c == "prompts":
        n = ep_arg(d, a.arg)
        path, missing = ph.phase8_prompts(d, n)
        print(f"Flow prompts -> {path}\nPack -> {d.ep_dir(n) / 'flow_production_pack.json'}")
        if missing:
            print(f"Missing reference images (make them from 06_sheets.txt): {', '.join(missing)}")
        print(f"Generate the clips in Flow (python flow_browser_helper.py), save into {d.clips_dir(n)}, then:\n"
              f"  python studio.py build {n} --from-flow --upload")
    elif c == "build":
        if not (a.from_flow or a.veo):
            raise SystemExit("Choose a source: --from-flow (your Flow downloads) or --veo (Gemini API)")
        build(d, ep_arg(d, a.arg), a)
    elif c == "continuity":
        n = ep_arg(d, a.arg)
        u = ph.phase9_continuity(d, n)
        print(f"Ledger updated for episode {n}.\nNew cliffhanger: {u.cliffhanger.new}\n"
              f"Next opening: {u.handoff.opening_opportunity}\nNext: python studio.py episode next")
    elif c == "revise":
        if not a.arg:
            raise SystemExit('Say what to change: python studio.py revise "..."')
        st = d.state()
        lp, n = st.get("last_phase"), st.get("current_episode") or 1
        if lp == 1:
            show_titles(ph.phase1_concept(d, a.arg))
        elif lp == 2:
            show_bible(ph.phase2_bible(d, feedback=a.arg))
        elif lp == 3:
            ph.phase3_arcs(d, feedback=a.arg)
            print("Arcs revised -> 03_arcs.json")
        elif lp == 4:
            s, e = st.get("last_plan", [1, 5])
            ph.phase4_plan(d, s, e, feedback=a.arg)
            print("Plan revised -> 04_episode_plan.json")
        elif lp == 5:
            ph.phase5_story(d, n, feedback=a.arg)
            print((d.ep_dir(n) / "05_story.md").read_text(encoding="utf-8"))
        elif lp in (6, 7, 8):
            ph.phase7_scenes(d, n, feedback=a.arg)
            ph.phase8_prompts(d, n)
            print("Scenes + prompts revised.")
        else:
            raise SystemExit("Nothing to revise (phase 9 is a record of what happened).")
    elif c == "auto":
        n = ph.next_episode_number(d)
        ph.phase5_story(d, n, qc=True)
        todo = ph.phase6_sheets(d, n)
        if todo:
            import os
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise SystemExit(f"Stopped: reference images missing {todo}. Make them from 06_sheets.txt "
                                 "or add GEMINI_API_KEY for automatic images.")
            made, waiting, failed = run_images(d, n)
            if waiting or failed:
                raise SystemExit(f"Stopped for you: new faces to approve {waiting} / failed {failed}. "
                                 "Check sheets/, run approve + images, then auto again.")
        ph.phase7_scenes(d, n)
        path, missing = ph.phase8_prompts(d, n)
        print(f"Episode {n} prompts -> {path}")
        if missing:
            raise SystemExit(f"Stopped: reference images missing {missing}. Make them once from 06_sheets.txt.")
        if a.veo:
            build(d, n, a)
        else:
            print("No --veo: make the clips in Flow, then run build --from-flow.")
    elif c == "status":
        st, lg = d.state(), ph.ledger(d)
        print(json.dumps({"drama": d.id, **st, "episodes_done": len(lg["episodes"])}, ensure_ascii=False, indent=1))
        b = d.read("bible", Bible)
        if b:
            for s in b.status:
                print(f"  {s.character_id}: {s.location} | {s.emotional_state} | wears {s.current_outfit} | goal: {s.objective}")
        if lg["handoff"]:
            print(f"\nNext opening: {lg['handoff']['opening_opportunity']}")
    elif c == "recap":
        for e in ph.ledger(d)["episodes"]:
            print(f"Ep{e['episode']}: {e['title']}\n  {e['summary']}\n  Cliffhanger: {e['ending_cliffhanger']}")
    elif c == "secrets":
        for s in d.read("bible", Bible).secrets:
            print(f"{s.secret_id} [{'REVEALED' if s.revealed else 'hidden'}] {s.what}\n  knows: {s.who_knows} | "
                  f"suspects: {s.who_suspects} | unaware: {s.who_unaware} | reveal: {s.planned_reveal}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
