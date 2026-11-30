"""--from-flow / --veo assembler: native-dialogue clips -> 1080x1920 episode with ducked score + Hindi captions."""
import json
from pathlib import Path

from common import MUSIC, ffmpeg, log, probe_duration, probe_streams
import video_engine

W, H, FPS, SR = 1080, 1920, 30, 48000


def _normalize(src, dst, mood_gain=None):
    """Scale/crop to 9:16 1080x1920, 30fps; loudness-normalize the clip's own dialogue (or add silence)."""
    has_audio = "Audio:" in probe_streams(src)
    dur = probe_duration(src)
    v = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},"
         "setsar=1,format=yuv420p[v]")
    if has_audio:
        args = ["-i", src, "-filter_complex",
                v + f";[0:a]aresample={SR},aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"apad,atrim=0:{dur:.3f}[a]", "-map", "[v]", "-map", "[a]"]
    else:
        args = ["-i", src, "-f", "lavfi", "-t", f"{dur:.3f}", "-i", f"anullsrc=r={SR}:cl=stereo",
                "-filter_complex", v, "-map", "[v]", "-map", "1:a"]
    ffmpeg(args + ["-c:v", "libx264", "-preset", "medium", "-crf", 18, "-c:a", "aac", "-b:a", "192k",
                   "-ar", SR, "-t", f"{dur:.3f}", dst])
    return dur, has_audio


def assemble_episode(pack_path, workdir, out_path, music_name="emotional.mp3", music_level=0.30):
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    workdir.mkdir(parents=True, exist_ok=True)
    norm, shots, missing = [], [], []
    for sc in pack["scenes"]:
        src = Path(sc["clip"])
        if not src.exists():
            missing.append(src.name)
            continue
        dst = workdir / f"norm_{sc['scene']:02d}.mp4"
        dur, has_audio = _normalize(src, dst)
        log(f"Flow: scene {sc['scene']:02d} {dur:.1f}s {'with dialogue audio' if has_audio else 'NO AUDIO (silence added)'}")
        norm.append(dst)
        shots.append({"dialogue": " ".join(sc.get("dialogue_hi") or []) or "…", "duration": dur})
    if missing:
        raise SystemExit(f"Missing clips: {', '.join(missing)}  (put them in {Path(pack['scenes'][0]['clip']).parent})")

    lst = workdir / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in norm), encoding="utf-8")
    joined = workdir / "joined.mp4"
    ffmpeg(["-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", joined])
    total = probe_duration(joined)

    voice = workdir / "dialogue.wav"
    ffmpeg(["-i", joined, "-vn", "-ar", SR, "-ac", 2, voice])
    score = MUSIC / music_name
    if not score.exists():
        score = MUSIC / "emotional.mp3"
    mix = workdir / "final_mix.wav"
    # sidechain: the clips' own dialogue drives the compressor on the score -> music dips whenever someone speaks
    ffmpeg(["-i", voice, "-stream_loop", -1, "-i", score, "-filter_complex",
            f"[1:a]atrim=0:{total:.3f},aresample={SR},volume={music_level},"
            f"afade=t=in:d=1,afade=t=out:st={max(0, total - 1.5):.3f}:d=1.5[bg];"
            "[0:a]asplit=2[vo][sc];"
            "[bg][sc]sidechaincompress=threshold=0.02:ratio=10:attack=20:release=400[duck];"
            "[vo][duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[out]",
            "-map", "[out]", "-ar", SR, "-ac", 2, mix])
    log(f"Flow: joined {len(norm)} clips, {total:.1f}s, score ducked under dialogue")
    video_engine.burn_final(joined, mix, shots, voice, total, workdir, out_path)
    log(f"Flow: final episode -> {out_path}")
    return out_path, total
