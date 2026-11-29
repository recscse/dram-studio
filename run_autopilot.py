"""Split Local-PC + Google-Colab-T4-GPU AI Cinema Studio autopilot.

  python run_autopilot.py --prepare-colab   # Stage 1 (Local PC): Groq screenplay + edge-tts + final_audio.mp3 + temp/colab_bundle.zip
  python run_autopilot.py --assemble-colab  # Stage 3 (Local PC): extract temp/rendered_clips.zip -> 1080x1920 + captions + YouTube
  python run_autopilot.py --test-render     # local render + verify, skip upload
  python run_autopilot.py --upload-only     # upload existing output/episode_<N>.mp4
  python run_autopilot.py                   # full autopilot (uses temp/rendered_clips.zip if present)
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from common import OUTPUT, TEMP, WORK, ffmpeg, get_dimensions, load_config, log, probe_duration, probe_streams  # noqa: E402
import audio_engine  # noqa: E402
import director  # noqa: E402
import video_engine  # noqa: E402


def verify(path, expected=None):
    w, h, _, _ = get_dimensions()
    info = probe_streams(path)
    ok_v = re.search(rf"Video: h264.*{w}x{h}", info) is not None
    ok_a = "Audio: aac" in info
    dur = probe_duration(path)
    ok_d = True if expected is None else abs(dur - expected) < 1.0
    subs = (WORK / "captions.ass").read_text(encoding="utf-8").count("Dialogue:") if (WORK / "captions.ass").exists() else 0
    exp_str = f"{expected:.2f}" if expected is not None else "n/a"
    log(f"Verify: video {w}x{h} h264={ok_v} | audio aac={ok_a} | duration {dur:.2f}s "
        f"(expected {exp_str}) ok={ok_d} | burned caption events={subs}")
    return ok_v and ok_a and ok_d and subs > 0


def cleanup_old_work(days=3, keep_ep=None):
    cutoff = time.time() - days * 86400
    for d in WORK.glob("ep*"):
        if not d.is_dir():
            continue
        if keep_ep is not None and d.name == f"ep{keep_ep}":
            continue
        if d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            log(f"Cleanup: removed stale work folder {d.name}")


def compile_season(sp, ep):
    """When a series season finishes, stitch all its episodes into one '[FULL]' binge video."""
    from story_engine.series_engine import SERIES_DIR

    root = SERIES_DIR / sp["series_id"]
    nums = [json.loads(f.read_text(encoding="utf-8")).get("episode_number") for f in sorted(root.glob("episode_*.json"))]
    nums = [n for n in nums if n] + [ep]
    eps = [OUTPUT / f"episode_{n}.mp4" for n in nums]
    eps = [p for p in eps if p.exists()]
    if len(eps) < 2:
        log("Season compiler: fewer than 2 rendered episodes found; skipping.")
        return None
    lst = WORK / "season_concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n".replace("\\", "/") for p in eps), encoding="utf-8")
    out = OUTPUT / f"FULL_{sp['series_id']}.mp4"
    log(f"Season compiler: stitching {len(eps)} episodes -> {out.name}")
    ffmpeg(["-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", "-movflags", "+faststart", out])
    log(f"Season compiler: created {out.name} ({probe_duration(out) / 60:.1f} min)")
    return out


def compile_movie(state):
    eps = sorted(
        OUTPUT.glob("episode_*.mp4"),
        key=lambda p: int(m.group(1)) if (m := re.search(r"episode_(\d+)", p.name)) else 0,
    )
    if len(eps) < 2:
        log("Movie compiler: need at least 2 rendered episodes in output/; skipping.")
        return None
    recent = eps[-7:]
    lst = WORK / "movie_concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n".replace("\\", "/") for p in recent), encoding="utf-8")
    n1 = re.search(r"episode_(\d+)", recent[0].name).group(1)
    n2 = re.search(r"episode_(\d+)", recent[-1].name).group(1)
    out = OUTPUT / f"movie_ep{n1}_{n2}.mp4"
    log(f"Movie compiler: stitching {len(recent)} episodes ({recent[0].name}..{recent[-1].name}) -> {out.name}")
    ffmpeg(["-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", "-movflags", "+faststart", out])
    log(f"Movie compiler: created {out.name} ({probe_duration(out):.1f}s)")
    return out


def prepare_local_stage(state, fresh):
    """Stage 1 (Local PC): Generate 12-shot screenplay, shot_01..12.mp3, final_audio.mp3, and temp/colab_bundle.zip."""
    ep = state["video_number"]
    genre_id = director.get_genre_spec(state)["id"]
    work = WORK / f"ep{ep}"
    if fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    log(f"=== Video #{ep} ({genre_id}) [Local PC Stage] ===")
    sp_file = work / "screenplay.json"
    if sp_file.exists():
        sp = json.loads(sp_file.read_text(encoding="utf-8"))
        log("[1/3] Screenplay: reusing cached screenplay.json")
    else:
        log("[1/3] Screenplay (Groq)")
        sp = director.write_screenplay(state)
        sp["episode_number"] = ep
        sp_file.write_text(json.dumps(sp, indent=2, ensure_ascii=False), encoding="utf-8")
    shots = sp["shots"]
    log(f"      Title: {sp['youtube_title']} ({len(shots)} shots)")

    log("[2/3] Multi-actor edge-tts + rain/metro ambience + auto-ducked final_audio.mp3")
    audio_engine.ensure_music()
    audio_engine.build_voices(shots, work)
    voice, mix_wav, total = audio_engine.build_mix(shots, work)
    sp["total_duration"] = round(total, 3)
    sp_file.write_text(json.dumps(sp, indent=2, ensure_ascii=False), encoding="utf-8")

    bundle = TEMP / "colab_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sp_file, arcname="screenplay.json")
        for s in shots:
            mp3 = Path(s["voice_mp3"])
            zf.write(mp3, arcname=f"shot_{s['shot_id']:02d}.mp3")
    log(f"Prepared Colab GPU bundle: {bundle} ({bundle.stat().st_size / 1024:.0f} KB)")
    return work, sp, voice, mix_wav, total, bundle


def render(state, fresh, clips_zip=None):
    work, sp, voice, mix_wav, total, _ = prepare_local_stage(state, fresh)
    ep = state["video_number"]
    shots = sp["shots"]
    t0 = time.time()

    cfg = load_config()
    zpath = Path(clips_zip) if clips_zip else (TEMP / "rendered_clips.zip")
    if zpath.exists():
        log(f"[3/3] Upscaling Colab T4 GPU clips from {zpath} -> 1080x1920 + 35mm grain + Groq captions")
        vid = video_engine.assemble_from_colab_zip(zpath, shots, work, audio_engine.OUTRO, ep=ep)
    elif cfg.get("gpu_backend") == "modal":
        log("[3/3] Modal GPU: identity-locked keyframes + Wan 2.2 key-shot motion -> 1080x1920")
        vid = video_engine.assemble_from_modal(shots, work, audio_engine.OUTRO, ep=ep,
                                               registry_path=sp.get("registry_path"))
    else:
        log("[3/3] Local visual render (Pollinations.ai 768x1344 + seedance/FFmpeg motion)")
        video_engine.make_frames(shots, work, base_seed=ep * 100 + 200, model=sp.get("image_model", "flux-realism"))
        vid = video_engine.assemble(shots, work, audio_engine.OUTRO)

    out = OUTPUT / f"episode_{ep}.mp4"
    mix_in = work / "final_audio.mp3" if (work / "final_audio.mp3").exists() else mix_wav
    video_engine.burn_final(vid, mix_in, shots, voice, total, work, out)
    shutil.copy(work / "captions.ass", WORK / "captions.ass")
    log(f"Rendered {out} in {time.time() - t0:.0f}s")
    cleanup_temp()
    return out, sp, total


def cleanup_temp():
    """Delete temporary files/clips in temp/ after final MP4 is saved in output/."""
    if not TEMP.exists():
        return
    removed = 0
    for item in TEMP.iterdir():
        try:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
            removed += 1
        except Exception as e:  # noqa: BLE001
            log(f"Cleanup: failed to remove {item.name}: {e}")
    if removed:
        log(f"Cleanup: removed {removed} temporary item(s) from temp/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-colab", action="store_true", help="run Local PC screenplay + audio stage and write temp/colab_bundle.zip")
    ap.add_argument("--assemble-colab", action="store_true", help="assemble temp/rendered_clips.zip into 1080x1920 master + captions")
    ap.add_argument("--clips-zip", default="", help="optional path to rendered_clips.zip")
    ap.add_argument("--test-render", action="store_true", help="render + verify, ask before uploading")
    ap.add_argument("--upload-only", action="store_true", help="publish existing output/episode_<N>.mp4")
    ap.add_argument("--private", action="store_true", help="upload as private")
    ap.add_argument("--fresh", action="store_true", help="discard cached work for this episode")
    ap.add_argument("--compile-movie", action="store_true", help="stitch last 7 episodes into compilation movie")
    a = ap.parse_args()

    cfg = load_config()
    state = director.load_state()
    ep = state["video_number"]
    cleanup_old_work(days=3, keep_ep=ep)

    if a.prepare_colab:
        prepare_local_stage(state, a.fresh)
        return

    if a.assemble_colab:
        zpath = Path(a.clips_zip) if a.clips_zip else (TEMP / "rendered_clips.zip")
        if not zpath.exists():
            log(f"Missing {zpath}. Download rendered_clips.zip from Colab/Drive into temp/ first.")
            sys.exit(1)
        out, sp, total = render(state, fresh=False, clips_zip=zpath)
        if not verify(out, total):
            log("Verification FAILED")
            sys.exit(1)
        log("Colab assembly verification passed.")
    elif a.upload_only:
        out = OUTPUT / f"episode_{ep}.mp4"
        sp_file = WORK / f"ep{ep}" / "screenplay.json"
        if not out.exists() or not sp_file.exists():
            log(f"Upload-only failed: missing {out} or {sp_file}")
            sys.exit(1)
        sp = json.loads(sp_file.read_text(encoding="utf-8"))
        if not verify(out):
            log("Verification FAILED")
            sys.exit(1)
    else:
        out, sp, total = render(state, a.fresh, clips_zip=(a.clips_zip or None))
        if not verify(out, total):
            log("Verification FAILED")
            sys.exit(1)
        log("Verification passed.")

    privacy = "private" if a.private else cfg.get("upload_privacy", "public")
    if a.test_render and not a.upload_only:
        if not sys.stdin.isatty():
            log("Test render done. Non-interactive session: skipping upload.")
            return
        try:
            ans = input("Upload this episode to YouTube as PRIVATE test now? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans != "y":
            log("Upload skipped.")
            return
        privacy = "private"

    if not a.upload_only and not cfg.get("auto_upload", True):
        log("auto_upload is disabled in studio_config.json; skipping upload.")
        return

    import publisher
    publisher.publish(out, sp, ep, privacy)

    season_done = (sp.get("mode") == "series" and cfg.get("compile_full_season", True)
                   and int(sp.get("episode_in_season", 0)) >= int(cfg["episodes_per_season"]))
    if season_done:
        movie = compile_season(sp, ep)
        if movie:
            title = f"[FULL] {sp['series_title']}"[:95]
            desc = (f"{sp['series_title']} - all {cfg['episodes_per_season']} episodes in one video.\n"
                    f"{sp.get('youtube_description', '')}")
            publisher.publish_compilation(movie, title, desc, privacy)
    elif a.compile_movie or (sp.get("mode") != "series" and ep % 7 == 0):
        movie = compile_movie(state)
        if movie:
            title = "Hindi Stories | Full Mini-Movie Compilation"
            desc = "Watch the full mini-movie compilation of our best stories!\n#HindiStories #FullMovie #Drama"
            publisher.publish_compilation(movie, title, desc, privacy)

    director.advance_series(state, sp)


if __name__ == "__main__":
    main()
