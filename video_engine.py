"""Cinema visuals: Colab clip upscaling/assembly, local Pollinations/FLUX fallback, 35mm grain, Groq Whisper captions."""
import concurrent.futures as cf
import io
import os
import random
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import wave
import zipfile
from pathlib import Path

from common import FPS, TEMP, ffmpeg, get_dimensions, log, probe_duration

XF = 0.12
GRADE = "eq=contrast=1.06:saturation=1.02:brightness=-0.02,noise=alls=6:allf=t+u"
CLIFF_TEXT = "Kaisi lagi kahani? Comment mein zaroor batayein!"
LIPSYNC_TIMEOUT = 40
I2V_TIMEOUT = 45
POLL_W, POLL_H = 768, 1344
VIDEO_SHOT_IDS = {1, 6, 12}

_dead_img_providers = set()
_dead_spaces = set()
_last_poll_ts = 0.0


# ---------------------------------------------------------------- local fallback frames
def _save_verified_image(raw_bytes, out):
    from PIL import Image
    if not raw_bytes or len(raw_bytes) <= 10_000:
        raise RuntimeError(f"image payload too small ({len(raw_bytes) if raw_bytes else 0} bytes)")
    img = Image.open(io.BytesIO(raw_bytes))
    img.verify()
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if img.width < 256 or img.height < 256:
        raise RuntimeError(f"unexpected image dimensions {img.size}")
    img.save(out, format="JPEG", quality=95)
    if out.stat().st_size <= 10_000:
        raise RuntimeError("saved JPEG <= 10KB")


def _pollinations(prompt, seed, out, fw=POLL_W, fh=POLL_H, model="flux-realism"):
    global _last_poll_ts
    last = RuntimeError("pollinations failed")
    for attempt in range(3):
        wait = 2.5 - (time.time() - _last_poll_ts)
        if _last_poll_ts and wait > 0:
            time.sleep(wait)
        _last_poll_ts = time.time()
        url = (
            f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt)}"
            f"?width={fw}&height={fh}&model={model}&nologo=true&seed={seed}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                _save_verified_image(resp.read(), out)
                return f"pollinations/{model}"
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < 2:
                time.sleep(2.5)
    raise last


def _hf_sdxl(prompt, out):
    if "hf-sdxl" in _dead_img_providers:
        raise RuntimeError("hf-inference SDXL skipped")
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN missing")
    from huggingface_hub import InferenceClient
    client = InferenceClient(provider="hf-inference", api_key=tok, timeout=35)
    try:
        img = client.text_to_image(prompt, model="stabilityai/stable-diffusion-xl-base-1.0")
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=95)
        _save_verified_image(buf.getvalue(), out)
        return "hf-inference/sdxl-1.0"
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "402" in msg or "410" in msg:
            _dead_img_providers.add("hf-sdxl")
        raise


def _hf_flux_space(prompt, seed, out, fw, fh):
    space = "black-forest-labs/FLUX.1-schnell"
    if space in _dead_img_providers:
        raise RuntimeError("FLUX.1-schnell Space quota exhausted")
    from gradio_client import Client
    from PIL import Image
    tok = os.environ.get("HF_TOKEN") or None
    try:
        client = Client(space, token=tok, verbose=False)
        res = client.predict(
            prompt=prompt, seed=seed, randomize_seed=False,
            width=fw, height=fh, num_inference_steps=4, api_name="/infer",
        )
        img_path = res[0] if isinstance(res, (list, tuple)) else res
        if isinstance(img_path, dict):
            img_path = img_path.get("path") or img_path.get("url")
        if not img_path or not Path(img_path).exists():
            raise RuntimeError(f"unexpected FLUX Space output {res!r}")
        with Image.open(img_path) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=95)
        _save_verified_image(buf.getvalue(), out)
        return "hf-space/FLUX.1-schnell"
    except Exception as e:  # noqa: BLE001
        if "exceeded" in str(e).lower() or "quota" in str(e).lower():
            _dead_img_providers.add(space)
        raise


def _cutaway_crop(shot, shots, out, fw, fh):
    from PIL import Image
    earlier = [s for s in shots if s["shot_id"] < shot["shot_id"] and s.get("is_real") and Path(s["frame"]).exists()]
    if not earlier:
        return False
    same_speaker = [s for s in earlier if s["speaker"] == shot["speaker"]]
    src_shot = (same_speaker or earlier)[-1]
    with Image.open(src_shot["frame"]) as im:
        im = im.convert("RGB")
        iw, ih = im.size
        cw, ch = int(iw * 0.62), int(ih * 0.62)
        x_off = int((iw - cw) * (0.25 if shot["shot_id"] % 2 else 0.75))
        y_off = int((ih - ch) * 0.22)
        crop = im.crop((x_off, y_off, x_off + cw, y_off + ch)).resize((fw, fh), Image.Resampling.LANCZOS)
        crop.save(out, format="JPEG", quality=95)
    shot["cutaway"] = True
    log(f"Video: frame {shot['shot_id']:02d} via cinema close-up crop from shot {src_shot['shot_id']:02d} ({src_shot['speaker']})")
    return True


def _placeholder(shot, out, fw, fh):
    from PIL import Image, ImageDraw, ImageFilter
    pal = {"suspense": ((10, 20, 45), (70, 30, 60)), "emotional": ((60, 25, 20), (180, 110, 60)),
           "twist": ((40, 0, 0), (10, 10, 10))}[shot["mood"]]
    img = Image.new("RGB", (fw, fh))
    d = ImageDraw.Draw(img)
    for y in range(fh):
        t = y / (fh - 1)
        d.line([(0, y), (fw, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(*pal)))
    rnd = random.Random(shot["shot_id"])
    for _ in range(40):
        x, y, r = rnd.randint(0, fw), rnd.randint(0, fh), rnd.randint(20, 120)
        c = tuple(min(255, v + 60) for v in pal[1])
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    cx = fw // 2
    d.ellipse([cx - 110, int(fh * 0.31), cx + 110, int(fh * 0.49)], fill=(5, 5, 8))
    d.rounded_rectangle([cx - 230, int(fh * 0.48), cx + 230, fh], radius=160, fill=(5, 5, 8))
    img.filter(ImageFilter.GaussianBlur(6)).save(out, quality=95)


def make_frames(shots, workdir, base_seed=200, model="flux-realism"):
    fw, fh = POLL_W, POLL_H
    fdir = workdir / "frames"
    fdir.mkdir(exist_ok=True)
    for s in shots:
        out = fdir / f"shot_{s['shot_id']:02d}.jpg"
        s["frame"] = str(out)
        if out.exists() and out.stat().st_size > 10_000:
            s["is_real"] = True
            continue
        prompt = s["visual_prompt"]
        seed = base_seed + s["shot_id"]
        gen_errs = []
        for label, fn in (
            ("Pollinations", lambda: _pollinations(prompt, seed, out, fw, fh, model=model)),
            ("HF-SDXL", lambda: _hf_sdxl(prompt, out)),
            ("HF-FLUX-Space", lambda: _hf_flux_space(prompt, seed, out, fw, fh)),
        ):
            try:
                src = fn()
                s["is_real"] = True
                log(f"Video: frame {s['shot_id']:02d} via {src}")
                break
            except Exception as e:  # noqa: BLE001
                gen_errs.append(f"{label}: {str(e)[:70]}")
        else:
            if not _cutaway_crop(s, shots, out, fw, fh):
                raise RuntimeError(
                    f"Frame {s['shot_id']:02d} failed on all backends ({' | '.join(gen_errs)}) "
                    "and no earlier real frame exists to crop."
                )
    return shots


# ---------------------------------------------------------------- Colab clip assembly & local fallback
MOTIONS = [
    ("min(1.05+0.0012*on,1.25)", "iw/2-(iw/zoom/2)+3*sin(on*0.17)", "ih/2-(ih/zoom/2)+2*cos(on*0.13)"),
    ("max(1.25-0.0012*on,1.05)", "iw/2-(iw/zoom/2)+3*cos(on*0.15)", "ih/2-(ih/zoom/2)+2*sin(on*0.19)"),
    ("1.18", "(iw-iw/zoom)*on/{n}", "ih/2-(ih/zoom/2)+2*sin(on*0.16)"),
    ("1.18", "(iw-iw/zoom)*(1-on/{n})", "ih/2-(ih/zoom/2)+2*cos(on*0.16)"),
    ("min(1.06+0.0022*on,1.32)", "iw/2-(iw/zoom/2)+4*sin(on*0.28)", "ih/3-(ih/zoom/3)+3*cos(on*0.23)"),
]


def _upscale_clip(src_mp4, out_mp4, length, w, h):
    ffmpeg([
        "-stream_loop", "-1", "-i", src_mp4, "-t", f"{length:.3f}", "-an", "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},fps={FPS},{GRADE},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, out_mp4,
    ])


def _motion_clip_from_image(img_path, out_mp4, length, shot, w, h):
    sw, sh = int(w * 1.5), int(h * 1.5)
    n = max(1, int(round(length * FPS)))
    emo = str(shot.get("emotion", "")).lower()
    if shot.get("cutaway"):
        idx = 3 if shot["shot_id"] % 2 else 2
    elif emo in ("angry", "shocked") or (shot["shot_type"] == "closeup_dialogue" and shot["shot_id"] % 2):
        idx = 4
    else:
        idx = shot["shot_id"] % 4
    z, x, y = MOTIONS[idx]
    x, y = x.format(n=n), y.format(n=n)
    vf = (f"scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos,crop={sw}:{sh},"
          f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={w}x{h}:fps={FPS},"
          f"{GRADE},vignette=PI/5,format=yuv420p")
    ffmpeg(["-loop", 1, "-i", img_path, "-t", f"{length:.3f}", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, "-r", FPS, out_mp4])


def _concat_xfade(clips, shots, workdir):
    args, chain, offset, prev = [], [], 0.0, "[0:v]"
    for c in clips:
        args += ["-i", c]
    for i, s in enumerate(shots, 1):
        offset += s["duration"]
        lbl = f"[x{i}]"
        chain.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={offset:.3f}{lbl}")
        prev = lbl
    out = workdir / "video_noaudio.mp4"
    ffmpeg(args + ["-filter_complex", ";".join(chain), "-map", prev, "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", 18, "-pix_fmt", "yuv420p", out])
    log(f"Video: assembled {probe_duration(out):.2f}s with {len(shots)} rapid cuts")
    return out


def assemble_from_colab_zip(zip_path, shots, workdir, outro_len, ep=1):
    """Extract rendered_clips.zip to temp/ep<N>, upscale all clips to 1080x1920 with 35mm grain, and cross-cut."""
    w, h, _, _ = get_dimensions()
    extract_dir = TEMP / f"ep{ep}" / "colab_clips"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    log(f"Video: extracted {zip_path} -> {extract_dir}")

    clips = []
    last_src = None
    for s in shots:
        sid = s["shot_id"]
        length = s["duration"] + XF
        out_c = workdir / f"clip_{sid:02d}.mp4"
        colab_mp4 = extract_dir / f"clip_{sid:02d}.mp4"
        colab_jpg = extract_dir / f"shot_{sid:02d}.jpg"
        if colab_mp4.exists() and colab_mp4.stat().st_size > 10_000:
            _upscale_clip(colab_mp4, out_c, length, w, h)
            last_src = ("mp4", colab_mp4)
            log(f"Video: upscaled Colab clip {sid:02d} -> {w}x{h}")
        elif colab_jpg.exists():
            _motion_clip_from_image(colab_jpg, out_c, length, s, w, h)
            last_src = ("jpg", colab_jpg)
        else:
            raise FileNotFoundError(f"Missing clip_{sid:02d}.mp4 or shot_{sid:02d}.jpg in {zip_path}")
        clips.append(out_c)

    outro_c = workdir / "clip_outro.mp4"
    if last_src and last_src[0] == "mp4":
        ffmpeg([
            "-stream_loop", "-1", "-i", last_src[1], "-t", f"{outro_len:.3f}", "-an",
            "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},fps={FPS},"
                   f"eq=brightness=-0.25:contrast=1.1:saturation=0.6,boxblur=6,{GRADE},format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, outro_c,
        ])
    else:
        make_outro(shots, workdir, outro_len)
    clips.append(outro_c)
    return _concat_xfade(clips, shots, workdir)


def _pick_animated(shots, n):
    """Spend GPU video seconds where motion matters: hook, twists, action, then alternating dialogue."""
    def score(s):
        sid = s["shot_id"]
        return (3 if sid == 1 else 0) + (3 if sid == len(shots) else 0) + (2 if s.get("mood") == "twist" else 0) \
            + (2 if s.get("shot_type") == "wide_action" else 0) + (1 if sid % 2 else 0)
    return {s["shot_id"] for s in sorted(shots, key=score, reverse=True)[:max(0, n)]}


def ensure_portraits(renderer, registry_path, shots, workdir):
    """Generate each character's reference portrait ONCE and store it in the series registry."""
    from character_engine import CharacterRegistry

    reg = CharacterRegistry(Path(registry_path))
    needed = sorted({c for s in shots for c in s.get("characters", [s["speaker"]])})
    missing = [reg.get(c) for c in needed if reg.get(c) and not (
        reg.get(c).reference_images and Path(reg.get(c).reference_images[0]).exists())]
    if missing:
        log(f"Modal GPU: generating reference portraits for {[p.character_id for p in missing]}")
        jpgs = renderer.make_portraits.remote(
            [{"prompt": p.to_prompt_fragment(), "seed": p.seed} for p in missing])
        ref_dir = Path(registry_path).parent / "refs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for p, data in zip(missing, jpgs):
            path = ref_dir / f"{p.character_id}.jpg"
            path.write_bytes(data)
            p.reference_images = [str(path)]
            reg.register(p)
    for s in shots:
        prof = reg.get(s.get("focus") or s["speaker"])
        s["reference_images"] = list(prof.reference_images) if prof else []
    return reg


def _apply_lipsync(shots, workdir, cfg):
    """LatentSync on dialogue close-ups where the speaker is on camera. Failures keep the original clip."""
    lcfg = cfg.get("lipsync", {})
    if not lcfg.get("enabled"):
        return
    targets = [s for s in shots if s.get("shot_type") == "closeup_dialogue"
               and (s.get("focus") or s["speaker"]) == s["speaker"] and s.get("voice_wav")]
    todo = [s for s in targets if not (workdir / f"lip_{s['shot_id']:02d}.mp4").exists()]
    w, h, _, _ = get_dimensions()
    if todo:
        import modal
        items = []
        for s in todo:
            small = workdir / f"lipin_{s['shot_id']:02d}.mp4"
            ffmpeg(["-i", workdir / f"clip_{s['shot_id']:02d}.mp4", "-vf", "scale=540:-2,fps=25",
                    "-an", "-c:v", "libx264", "-crf", 18, small])
            items.append({"video_mp4": small.read_bytes(), "audio_wav": Path(s["voice_wav"]).read_bytes(),
                          "seed": s["shot_id"]})
        log(f"Modal GPU: LatentSync lip-sync on shots {[s['shot_id'] for s in todo]}")
        try:
            res = modal.Cls.from_name(lcfg.get("app", "drama-studio-av"), "LipSync")().sync.remote(items)
        except Exception as e:  # noqa: BLE001
            log(f"Lip-sync unavailable ({type(e).__name__}: {str(e)[:150]}); keeping un-synced clips")
            return
        for s, data in zip(todo, res):
            if data:
                (workdir / f"lip_{s['shot_id']:02d}.mp4").write_bytes(data)
            else:
                log(f"  ! lip-sync failed for shot {s['shot_id']:02d} (no face?); keeping original")
    for s in targets:
        lip = workdir / f"lip_{s['shot_id']:02d}.mp4"
        if lip.exists():
            _upscale_clip(lip, workdir / f"clip_{s['shot_id']:02d}.mp4", s["duration"] + XF, w, h)


def assemble_from_modal(shots, workdir, outro_len, ep=1, registry_path=None):
    """Identity-locked keyframes for every shot; Wan 2.2 motion for key shots; FFmpeg motion for the rest."""
    import modal
    from common import load_config

    cfg = load_config()
    mcfg = cfg.get("modal", {})
    w, h, _, _ = get_dimensions()
    kw, kh = mcfg.get("keyframe_size", [768, 1344])
    vw, vh = mcfg.get("video_size", [480, 832])
    if str(cfg.get("aspect_ratio", "9:16")).strip() == "16:9":
        kw, kh, vw, vh = kh, kw, vh, vw
    renderer = modal.Cls.from_name(mcfg.get("app", "drama-studio-gpu"), "StudioRenderer")()

    if registry_path:
        ensure_portraits(renderer, registry_path, shots, workdir)

    # 1) keyframes (one batch call)
    todo = [s for s in shots if not (workdir / f"key_{s['shot_id']:02d}.jpg").exists()]
    if todo:
        log(f"Modal GPU: {len(todo)} identity-locked keyframes")
        items = []
        for s in todo:
            ref = s.get("reference_images") or []
            items.append({"prompt": s["visual_prompt"],
                          "seed": int(s.get("character_seed", 0)) + ep * 100 + s["shot_id"],
                          "ref_jpg": Path(ref[0]).read_bytes() if ref and Path(ref[0]).exists() else None})
        for s, data in zip(todo, renderer.make_keyframes.remote(items, kw, kh, mcfg.get("ip_adapter_scale", 0.6))):
            (workdir / f"key_{s['shot_id']:02d}.jpg").write_bytes(data)
    for s in shots:
        s["frame"] = str(workdir / f"key_{s['shot_id']:02d}.jpg")

    # 2) real motion for key shots only (one batch call)
    animated = _pick_animated(shots, int(mcfg.get("animated_shots_per_episode", 6)))
    todo = [s for s in shots if s["shot_id"] in animated and not (workdir / f"modal_raw_{s['shot_id']:02d}.mp4").exists()]
    if todo:
        log(f"Modal GPU: animating shots {[s['shot_id'] for s in todo]} with Wan 2.2")
        def _motion_text(s):
            keep = ("The person keeps facing the camera, face fully visible and in frame, natural blinking, "
                    "subtle expressive head movement. " if s.get("shot_type") == "closeup_dialogue" else "")
            return f"{keep}{s['motion_prompt']}. {s['visual_prompt'][:300]}"

        items = [{"image_jpg": Path(s["frame"]).read_bytes(),
                  "prompt": _motion_text(s),
                  "seed": int(s.get("character_seed", 0)) + ep * 100 + s["shot_id"],
                  "seconds": min(5.0, float(s.get("duration", 5.0)) + XF)} for s in todo]
        for s, data in zip(todo, renderer.animate.remote(items, vw, vh)):
            (workdir / f"modal_raw_{s['shot_id']:02d}.mp4").write_bytes(data)

    # 3) upscale / FFmpeg motion, then cut together
    clips = []
    for s in shots:
        sid = s["shot_id"]
        out_c = workdir / f"clip_{sid:02d}.mp4"
        length = s["duration"] + XF
        raw = workdir / f"modal_raw_{sid:02d}.mp4"
        if sid in animated and raw.exists():
            _upscale_clip(raw, out_c, length, w, h)
        else:
            _motion_clip_from_image(s["frame"], out_c, length, s, w, h)
        clips.append(out_c)
    log(f"Video: {len(animated)} GPU-animated shots, {len(shots) - len(animated)} FFmpeg-motion shots")
    _apply_lipsync(shots, workdir, cfg)
    make_outro(shots, workdir, outro_len)
    clips.append(workdir / "clip_outro.mp4")
    return _concat_xfade(clips, shots, workdir)


def make_outro(shots, workdir, length):
    w, h, _, _ = get_dimensions()
    sw, sh = int(w * 1.5), int(h * 1.5)
    out = workdir / "clip_outro.mp4"
    vf = (f"scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
          f"zoompan=z='1.2+0.002*on':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={int(length * FPS)}:s={w}x{h}:fps={FPS},"
          f"eq=brightness=-0.25:contrast=1.1:saturation=0.6,boxblur=6,{GRADE},format=yuv420p")
    ffmpeg(["-loop", 1, "-i", shots[-1]["frame"], "-t", f"{length:.3f}", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", 19, "-r", FPS, out])
    return out


def _pollinations_video(prompt, raw_mp4):
    url = (
        f"https://video.pollinations.ai/prompt/{urllib.parse.quote(prompt)}"
        f"?model=seedance&width={POLL_W}&height={POLL_H}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=I2V_TIMEOUT) as resp:
        data = resp.read()
    if not data or len(data) < 30_000:
        raise RuntimeError(f"seedance video payload too small ({len(data) if data else 0} bytes)")
    raw_mp4.write_bytes(data)


def assemble(shots, workdir, outro_len):
    w, h, _, _ = get_dimensions()
    clips = []
    for s in shots:
        out_c = workdir / f"clip_{s['shot_id']:02d}.mp4"
        length = s["duration"] + XF
        used_ai_vid = False
        if s["shot_id"] in VIDEO_SHOT_IDS:
            raw_mp4 = workdir / f"seedance_{s['shot_id']:02d}.mp4"
            v_prompt = f"{s['visual_prompt']}, {s.get('motion_prompt', '')}".strip(" ,")
            try:
                _pollinations_video(v_prompt, raw_mp4)
                _upscale_clip(raw_mp4, out_c, length, w, h)
                used_ai_vid = True
                log(f"Video: clip {s['shot_id']:02d} via Pollinations seedance AI video")
            except Exception as e:  # noqa: BLE001
                log(f"Video: clip {s['shot_id']:02d} seedance fallback ({type(e).__name__}: {str(e)[:60]}) -> FFmpeg motion")
        if not used_ai_vid:
            _motion_clip_from_image(s["frame"], out_c, length, s, w, h)
            log(f"Video: clip {s['shot_id']:02d} rendered ({s['shot_type']}, {s.get('emotion', s['mood'])})")
        clips.append(out_c)
    clips.append(make_outro(shots, workdir, outro_len))
    return _concat_xfade(clips, shots, workdir)


# ---------------------------------------------------------------- captions
def _ts(t):
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(t):
    t = t.replace("दवाजा", "दरवाज़ा").replace("शूनी", "शून्य")
    return t.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def _groq_whisper_words(audio_path):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    from groq import Groq
    client = Groq(api_key=api_key)
    with open(audio_path, "rb") as f:
        tr = client.audio.transcriptions.create(
            file=(Path(audio_path).name, f.read()),
            model="whisper-large-v3-turbo",
            language="hi",
            response_format="verbose_json",
            timestamp_granularities=["word"],
        )
    raw = getattr(tr, "words", None) or (tr.model_extra or {}).get("words", [])
    words = []
    for item in raw:
        w = (item["word"] if isinstance(item, dict) else getattr(item, "word", "")).strip()
        s = float(item["start"] if isinstance(item, dict) else getattr(item, "start", 0.0))
        e = float(item["end"] if isinstance(item, dict) else getattr(item, "end", s + 0.2))
        if w:
            words.append((s, e, w))
    if not words:
        raise RuntimeError("Groq whisper returned 0 words")
    return words


def _local_whisper_words(voice_wav):
    import numpy as np
    from faster_whisper import WhisperModel
    with tempfile.TemporaryDirectory() as td:
        wav16 = Path(td) / "voice_16k.wav"
        ffmpeg(["-i", voice_wav, "-ar", 16000, "-ac", 1, "-c:a", "pcm_s16le", wav16])
        with wave.open(str(wav16), "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio, language="hi", word_timestamps=True, vad_filter=False)
    words = [(w.start, w.end, w.word.strip()) for seg in segs for w in (seg.words or []) if w.word.strip()]
    if not words:
        raise RuntimeError("faster-whisper returned 0 words")
    return words


def transcribe_words(voice_wav):
    try:
        log("Captions: running Groq whisper-large-v3-turbo...")
        words = _groq_whisper_words(voice_wav)
        log(f"Captions: {len(words)} word timestamps (Groq)")
        return words
    except Exception as e:  # noqa: BLE001
        log(f"Captions: Groq whisper failed ({e}); trying local faster-whisper...")
    try:
        words = _local_whisper_words(voice_wav)
        log(f"Captions: {len(words)} word timestamps (faster-whisper)")
        return words
    except Exception as e:  # noqa: BLE001
        log(f"Captions: local whisper failed ({e}); using script timing.")
        return None


def _script_words(shots):
    words, t = [], 0.0
    for s in shots:
        toks = s["dialogue"].split()
        speak = max(0.3, s["duration"] - 0.15)
        for i, w in enumerate(toks):
            words.append((t + speak * i / len(toks), t + speak * (i + 1) / len(toks), w))
        t += s["duration"]
    return words


def write_ass(shots, words, total, path, font):
    w, h, _, _ = get_dimensions()
    margin_v = 480 if h > w else 100
    cap_size = 76 if h > w else 56
    cliff_size = 82 if h > w else 64
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{cap_size},&H00FFFFFF,&H0000FFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,1,5,2,2,60,60,{margin_v},1
Style: Cliff,{font},{cliff_size},&H0000FFFF,&H00FFFFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,1,6,4,5,80,80,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    chunks = [words[i:i + 3] for i in range(0, len(words), 3)]
    for ci, ch in enumerate(chunks):
        next_chunk_start = chunks[ci + 1][0][0] if ci + 1 < len(chunks) else total - 1.55
        for j, (ws, we, _) in enumerate(ch):
            raw_end = ch[j + 1][0] if j + 1 < len(ch) else we + 0.12
            end = min(raw_end, next_chunk_start - 0.02) if j == len(ch) - 1 else raw_end
            if end <= ws:
                end = ws + 0.05
            txt = " ".join(("{\\c&H00FFFF&}" + _esc(word) + "{\\c&HFFFFFF&}") if k == j else _esc(word)
                           for k, (_, _, word) in enumerate(ch))
            ev.append(f"Dialogue: 0,{_ts(ws)},{_ts(end)},Cap,,0,0,0,,{{\\fad(30,0)}}{txt}")
    cs = total - 1.5
    ev.append(f"Dialogue: 1,{_ts(cs)},{_ts(total)},Cliff,,0,0,0,,{{\\fad(200,0)\\t(0,350,\\fscx108\\fscy108)}}"
              + CLIFF_TEXT.replace("? ", "?\\N"))
    path.write_text(hdr + "\n".join(ev) + "\n", encoding="utf-8")


def burn_final(video, mix, shots, voice_wav, total, workdir, out_path):
    words = transcribe_words(voice_wav) or _script_words(shots)
    fonts = workdir / "fonts"
    fonts.mkdir(exist_ok=True)
    font = "Arial"
    for src, name in ((r"C:\Windows\Fonts\Nirmala.ttc", "Nirmala UI"), (r"C:\Windows\Fonts\NirmalaB.ttf", "Nirmala UI"),
                      (r"C:\Windows\Fonts\arialbd.ttf", "Arial")):
        if Path(src).exists():
            shutil.copy(src, fonts / Path(src).name)
            font = name
            break
    ass = workdir / "captions.ass"
    write_ass(shots, words, total, ass, font)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        ffmpeg(["-i", video, "-i", mix, "-filter_complex",
                "[0:v]subtitles=captions.ass:fontsdir=fonts,format=yuv420p[v]",
                "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", 20,
                "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                "-t", f"{total:.3f}", out_path])
    finally:
        os.chdir(cwd)
    return out_path
