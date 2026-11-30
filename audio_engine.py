"""Multi-actor emotional voices (edge-tts), rain/metro ambience, sidechain-ducked mix."""
import asyncio
from pathlib import Path

from common import MUSIC, ffmpeg, log, probe_duration, retry

PAUSE = 0.15
OUTRO = 1.6
SR = 44100

BASE_VOICES = {
    "HERO": ("hi-IN-MadhurNeural", 0),
    "HEROINE": ("hi-IN-SwaraNeural", 0),
    "VILLAIN": ("hi-IN-MadhurNeural", -9),
    "NARRATOR": ("hi-IN-MadhurNeural", -12),
}

EMOTION_PROSODY = {
    "angry": ("+14%", 5),
    "shocked": ("+10%", 8),
    "crying": ("-8%", -4),
    "emotional": ("-8%", -4),
    "whisper": ("-10%", -6),
    "suspense": ("-10%", -6),
    "sarcastic": ("+2%", -2),
}

# Offline score & rain/metro ambience synthesis - royalty free by construction.
SCORES = {
    "suspense": "0.25*sin(2*PI*55*t)*(0.6+0.4*sin(2*PI*0.25*t))+0.12*sin(2*PI*82.4*t)"
                "+0.06*sin(2*PI*1046*t)*(0.5+0.5*sin(2*PI*3*t))*(lt(mod(t,4),0.5))"
                "+0.15*sin(2*PI*41*t)*exp(-6*mod(t,1.2))",
    "emotional": "0.14*sin(2*PI*220*t)+0.11*sin(2*PI*261.6*t)+0.10*sin(2*PI*329.6*t)"
                 "+0.08*sin(2*PI*110*t)*(0.7+0.3*sin(2*PI*0.2*t))"
                 "+0.05*sin(2*PI*659*t)*exp(-2*mod(t,2))",
    "twist": "0.22*sin(2*PI*49*t)*exp(-5*mod(t,0.5))+0.12*sin(2*PI*(110+20*sin(2*PI*0.5*t))*t)"
             "+0.07*sin(2*PI*466*t)*(0.5+0.5*sin(2*PI*8*t))",
}
STING = "0.9*sin(2*PI*(80*exp(-1.5*t))*t)*exp(-1.2*t)+0.3*sin(2*PI*40*t)*exp(-0.8*t)"


def _voice_cfg(speaker, emotion, voice=None, base_pitch=None):
    """Per-character voice from the registry (shot['voice']), else legacy role map."""
    if not voice:
        voice, base_pitch = BASE_VOICES.get(speaker, BASE_VOICES["HERO"])
    base_pitch = int(base_pitch or 0)
    rate, emo_pitch = EMOTION_PROSODY.get(str(emotion or "").lower(), ("+4%", 0))
    return {"voice": voice, "rate": rate, "pitch": f"{base_pitch + emo_pitch:+d}Hz"}


def ensure_music():
    """Create assets/music/{suspense,emotional,twist,sting,rain_metro}.mp3 with FFmpeg."""
    for name, expr in SCORES.items():
        out = MUSIC / f"{name}.mp3"
        if out.exists() and out.stat().st_size > 1000:
            continue
        log(f"Audio: synthesizing score {out.name}")
        ffmpeg(["-f", "lavfi", "-i", f"aevalsrc='{expr}':s={SR}:d=32",
                "-af", "aecho=0.8:0.85:300|700:0.35|0.2,lowpass=f=4000,afade=t=in:d=1,"
                       "afade=t=out:st=31:d=1,loudnorm=I=-20",
                "-ac", "2", "-b:a", "160k", out])
    sting = MUSIC / "sting.mp3"
    if not (sting.exists() and sting.stat().st_size > 1000):
        log("Audio: synthesizing sting.mp3")
        ffmpeg(["-f", "lavfi", "-i", f"aevalsrc='{STING}':s={SR}:d=3",
                "-af", "aecho=0.8:0.9:500:0.4,volume=1.5", "-ac", "2", "-b:a", "160k", sting])
    rain = MUSIC / "rain_metro.mp3"
    if not (rain.exists() and rain.stat().st_size > 1000):
        log("Audio: synthesizing rain_metro.mp3 ambience")
        ffmpeg(["-f", "lavfi", "-i", f"anoisesrc=c=pink:r={SR}:d=32",
                "-f", "lavfi", "-i", f"aevalsrc='0.18*sin(2*PI*58*t)*(0.5+0.5*sin(2*PI*0.12*t))':s={SR}:d=32",
                "-filter_complex", "[0:a]bandpass=f=1100:w=1600,volume=0.22[r];[1:a]lowpass=f=180,volume=0.35[m];[r][m]amix=inputs=2,aecho=0.6:0.4:80:0.25[out]",
                "-map", "[out]", "-ac", "2", "-b:a", "160k", rain])


@retry(tries=4, delay=3, label="edge-tts")
def _tts(text, cfg, out):
    import edge_tts

    async def run():
        await edge_tts.Communicate(text, cfg["voice"], rate=cfg["rate"], pitch=cfg["pitch"]).save(str(out))
    asyncio.run(run())
    if not out.exists() or out.stat().st_size < 500:
        raise RuntimeError("empty TTS output")


EMOTION_DESC = {
    "angry": "a sharp, angry, emotionally intense tone at a fast pace",
    "shocked": "a shocked, breathless, disbelieving tone",
    "crying": "a tearful, trembling, heartbroken tone at a slow pace",
    "whisper": "a soft, secretive whisper with tension",
    "sarcastic": "a mocking, sarcastic, confident tone",
    "calm": "a calm, steady, controlled tone at a moderate pace",
    "tense": "a tense, worried, urgent tone",
}


def _parler_batch(shots, vdir, seed_base=0):
    """Hindi voices via Indic Parler-TTS on Modal. Returns {shot_id: raw wav path} or {} on failure."""
    from common import load_config

    tts_cfg = load_config().get("tts", {})
    if tts_cfg.get("engine", "edge") != "indic_parler":
        return {}
    todo = [s for s in shots if not (vdir / f"shot_{s['shot_id']:02d}_raw.wav").exists()]
    try:
        if todo:
            import modal
            tts = modal.Cls.from_name(tts_cfg.get("app", "drama-studio-av"), "HindiTTS")()
            items = []
            for s in todo:
                spk = s.get("tts_speaker") or ("Divya" if "Swara" in str(s.get("voice")) else "Rohit")
                emo = EMOTION_DESC.get(str(s.get("emotion", "")).lower(), "an expressive dramatic tone")
                items.append({"text": s["dialogue"], "seed": seed_base + s["shot_id"],
                              "description": f"{spk} speaks in {emo}. Very clear close-up recording "
                                             f"with no background noise."})
            log(f"Audio: Indic Parler-TTS on Modal for {len(items)} lines")
            for s, data in zip(todo, tts.speak.remote(items)):
                (vdir / f"shot_{s['shot_id']:02d}_raw.wav").write_bytes(data)
        return {s["shot_id"]: vdir / f"shot_{s['shot_id']:02d}_raw.wav" for s in shots}
    except Exception as e:  # noqa: BLE001
        log(f"Audio: Parler-TTS failed ({type(e).__name__}: {str(e)[:150]}); falling back to edge-tts")
        return {}


def build_voices(shots, workdir):
    """Per-shot emotional voice clip -> shot_XX.mp3 + padded shot_XX.wav. Sets shot['duration']."""
    vdir = workdir / "voice"
    vdir.mkdir(exist_ok=True)
    parler = _parler_batch(shots, vdir)
    for s in shots:
        raw_mp3 = parler.get(s["shot_id"]) or (vdir / f"shot_{s['shot_id']:02d}_raw.mp3")
        mp3 = vdir / f"shot_{s['shot_id']:02d}.mp3"
        wav = vdir / f"shot_{s['shot_id']:02d}.wav"
        emo = s.get("emotion") or s.get("mood", "angry")
        if not parler:
            _tts(s["dialogue"], _voice_cfg(s["speaker"], emo, s.get("voice"), s.get("voice_pitch")), raw_mp3)
        # Subtle timbre/formant shift on VILLAIN so he sounds clearly distinct from HERO
        af_timbre = "asetrate=44100*0.92,atempo=1.087," if s["speaker"] == "VILLAIN" else ""
        trim = "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:"                "start_threshold=-45dB,areverse,loudnorm=I=-16:TP=-1.5:LRA=11," if parler else ""
        ffmpeg(["-i", raw_mp3, "-af", f"{trim}{af_timbre}aresample={SR}", "-ar", SR, "-ac", 2, "-b:a", "192k", mp3])
        ffmpeg(["-i", mp3, "-af", f"apad=pad_dur={PAUSE}", "-ar", SR, "-ac", 2, wav])
        s["voice_mp3"], s["voice_wav"] = str(mp3), str(wav)
        s["duration"] = round(probe_duration(wav), 3)
        log(f"Audio: shot {s['shot_id']:02d} [{s['speaker']:7} {emo:9}] {s['duration']:.2f}s")

    total = sum(s["duration"] for s in shots) + OUTRO
    if total > 58:
        tempo = min(1.22, total / 55.0)
        log(f"Audio: episode {total:.1f}s > 58s, tightening pacing x{tempo:.3f}")
        for s in shots:
            fast_mp3 = vdir / f"shot_{s['shot_id']:02d}.fast.mp3"
            ffmpeg(["-i", s["voice_mp3"], "-af", f"atempo={tempo:.4f}", "-b:a", "192k", fast_mp3])
            fast_mp3.replace(Path(s["voice_mp3"]))
            ffmpeg(["-i", s["voice_mp3"], "-af", f"apad=pad_dur={PAUSE}", "-ar", SR, "-ac", 2, s["voice_wav"]])
            s["duration"] = round(probe_duration(s["voice_wav"]), 3)
        log(f"Audio: tightened length {sum(s['duration'] for s in shots) + OUTRO:.1f}s")
    return shots


def build_mix(shots, workdir):
    """Concat dialogue, mix rain/metro ambience + mood score, duck under voices, export final_mix.wav & final_audio.mp3."""
    lst = workdir / "voices.txt"
    lst.write_text("".join(f"file '{s['voice_wav']}'\n".replace("\\", "/") for s in shots), encoding="utf-8")
    voice = workdir / "voice_track.wav"
    ffmpeg(["-f", "concat", "-safe", 0, "-i", lst, "-af", f"apad=pad_dur={OUTRO}", "-ar", SR, "-ac", 2, voice])

    segs = []
    for i, (mood, dur) in enumerate([(s["mood"], s["duration"]) for s in shots] + [("twist", OUTRO)]):
        seg = workdir / f"bed_{i:02d}.wav"
        ffmpeg(["-stream_loop", -1, "-ss", (i * 7.3) % 20, "-i", MUSIC / f"{mood}.mp3", "-t", dur,
                "-af", "afade=t=in:d=0.10", "-ar", SR, "-ac", 2, seg])
        segs.append(seg)
    blst = workdir / "bed.txt"
    blst.write_text("".join(f"file '{p}'\n".replace("\\", "/") for p in segs), encoding="utf-8")
    bed = workdir / "music_bed.wav"
    ffmpeg(["-f", "concat", "-safe", 0, "-i", blst, "-ar", SR, "-ac", 2, bed])

    total = sum(s["duration"] for s in shots) + OUTRO
    sting_at = int((total - OUTRO - 0.15) * 1000)
    mix_wav = workdir / "final_mix.wav"
    mix_mp3 = workdir / "final_audio.mp3"
    ffmpeg([
        "-i", voice, "-i", bed, "-stream_loop", -1, "-i", MUSIC / "rain_metro.mp3", "-i", MUSIC / "sting.mp3",
        "-filter_complex",
        f"[0:a]asplit=2[vo][sc];[1:a]volume=0.55[bg];[2:a]atrim=0:{total:.3f},volume=0.28[amb];"
        "[bg][amb]amix=inputs=2:duration=first:normalize=0[score_amb];"
        "[score_amb][sc]sidechaincompress=threshold=0.015:ratio=12:attack=15:release=350:makeup=1[duck];"
        f"[3:a]adelay={sting_at}|{sting_at},volume=0.9[st];"
        "[vo][duck][st]amix=inputs=3:duration=first:normalize=0,"
        "alimiter=limit=0.95,loudnorm=I=-14:TP=-1.5:LRA=11[out]",
        "-map", "[out]", "-ar", SR, "-ac", 2, mix_wav
    ])
    ffmpeg(["-i", mix_wav, "-b:a", "192k", mix_mp3])
    log(f"Audio: final ducked mix {probe_duration(mix_mp3):.2f}s -> {mix_mp3.name}")
    return voice, mix_wav, total
