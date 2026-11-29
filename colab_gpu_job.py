"""Standalone Google Colab 16GB T4 GPU worker (run via colab-mcp or `!python colab_gpu_job.py`).

Expects `screenplay.json` and `shot_01.mp3`..`shot_10.mp3` either inside `--work-dir` or `--bundle` (`colab_bundle.zip`).
Outputs `rendered_clips.zip` containing `clip_01.mp4`..`clip_10.mp4` (512x896, 24fps, lip-synced on closeup_dialogue).
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _pip_install():
    pkgs = ["diffusers", "transformers", "accelerate", "sentencepiece", "protobuf",
            "huggingface_hub", "librosa", "opencv-python", "imageio-ffmpeg", "spandrel", "facexlib"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U"] + pkgs, check=True)


def clear_vram():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def step_a_frames(shots, frames_dir, ep):
    if all((frames_dir / f"shot_{s['shot_id']:02d}.jpg").exists() and (frames_dir / f"shot_{s['shot_id']:02d}.jpg").stat().st_size > 10_000 for s in shots):
        for s in shots:
            s["frame"] = str(frames_dir / f"shot_{s['shot_id']:02d}.jpg")
        print("[Step A] All frames already exist; skipping RealVisXL load.")
        return

    import torch
    from diffusers import DPMSolverMultistepScheduler, DiffusionPipeline

    neg = (
        "plastic skin, airbrushed, smooth doll skin, 3d render, cgi, octane render, unreal engine, "
        "anime, cartoon, illustration, oversaturated, distorted face, extra fingers, watermark, text"
    )
    print("[Step A] Loading SG161222/RealVisXL_V5.0 (FP16, CPU offload) for 512x896 frames...")
    try:
        pipe = DiffusionPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, variant="fp16")
    except Exception:
        pipe = DiffusionPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    for s in shots:
        out_jpg = frames_dir / f"shot_{s['shot_id']:02d}.jpg"
        s["frame"] = str(out_jpg)
        if out_jpg.exists() and out_jpg.stat().st_size > 10_000:
            continue
        gen = torch.Generator("cpu").manual_seed(ep * 100 + s["shot_id"])
        img = pipe(
            prompt=s["visual_prompt"],
            negative_prompt=neg,
            width=512,
            height=896,
            num_inference_steps=26,
            guidance_scale=5.5,
            generator=gen,
        ).images[0]
        img.save(out_jpg, quality=95)
        print(f"  Frame {s['shot_id']:02d} saved ({out_jpg.stat().st_size // 1024} KB)")

    del pipe
    clear_vram()


def step_b_ltx_video(shots, raw_dir):
    import torch
    from diffusers import LTXImageToVideoPipeline
    from diffusers.utils import export_to_video
    from PIL import Image
    from transformers import T5EncoderModel, T5TokenizerFast

    neg_prompt = "static image, frozen face, worst quality, inconsistent motion, blurry, jittery, morphing"
    prompts = []
    for s in shots:
        mp = s.get("motion_prompt") or "subtle live action camera drift, blinking, breathing, rain falling"
        prompts.append(f"cinematic live action film footage, {mp}, {s['visual_prompt'][:160]}")

    embeds_path = raw_dir / "ltx_embeds.pt"
    if not embeds_path.exists():
        print("[Step B1] Loading T5 text_encoder directly to T4 GPU (keeps 12GB CPU RAM safe)...")
        tok = T5TokenizerFast.from_pretrained("Lightricks/LTX-Video", subfolder="tokenizer")
        t5 = T5EncoderModel.from_pretrained(
            "Lightricks/LTX-Video", subfolder="text_encoder",
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0},
        )
        t5.eval()

        def _enc(text):
            inp = tok(text, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
            with torch.no_grad():
                out = t5(inp.input_ids.cuda(), attention_mask=inp.attention_mask.cuda())[0]
            return out.cpu(), inp.attention_mask.cpu()

        neg_emb, neg_mask = _enc(neg_prompt)
        pos_list = [_enc(p) for p in prompts]
        torch.save({"neg": (neg_emb, neg_mask), "pos": pos_list}, embeds_path)
        del t5, tok
        clear_vram()

    saved = torch.load(embeds_path, map_location="cpu", weights_only=True)
    neg_emb, neg_mask = saved["neg"]
    pos_list = saved["pos"]

    print("[Step B2] Loading Lightricks/LTX-Video transformer + VAE (text_encoder=None, ~4.5GB)...")
    try:
        pipe = LTXImageToVideoPipeline.from_pretrained(
            "Lightricks/LTX-Video", text_encoder=None, tokenizer=None,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
    except Exception:
        pipe = LTXImageToVideoPipeline.from_pretrained(
            "Lightricks/LTX-Video", text_encoder=None, tokenizer=None,
            torch_dtype=torch.float16, low_cpu_mem_usage=True,
        )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = pipe.transformer.dtype

    for s, (pos_emb, pos_mask) in zip(shots, pos_list):
        out_mp4 = raw_dir / f"clip_{s['shot_id']:02d}.mp4"
        s["raw_video"] = str(out_mp4)
        if out_mp4.exists() and out_mp4.stat().st_size > 10_000:
            continue
        init_im = Image.open(s["frame"]).convert("RGB").resize((512, 896), Image.Resampling.LANCZOS)
        # 8k + 1 frame count in [73, 121] matching audio duration at 24fps
        dur = float(s.get("duration", 4.0))
        target_f = min(121, max(73, ((int(round(dur * 24)) - 1) // 8) * 8 + 1))
        for nf in ((target_f, 73) if target_f > 73 else (73,)):
            try:
                frames = pipe(
                    image=init_im,
                    prompt_embeds=pos_emb.to(device=dev, dtype=dt),
                    prompt_attention_mask=pos_mask.to(device=dev),
                    negative_prompt_embeds=neg_emb.to(device=dev, dtype=dt),
                    negative_prompt_attention_mask=neg_mask.to(device=dev),
                    width=512,
                    height=896,
                    num_frames=nf,
                    num_inference_steps=24,
                    guidance_scale=3.0,
                ).frames[0]
                export_to_video(frames, str(out_mp4), fps=24)
                print(f"  LTX-Video clip {s['shot_id']:02d} generated ({nf} frames @ 24fps)")
                break
            except Exception as e:
                print(f"  LTX-Video retry/error shot {s['shot_id']:02d} ({nf}f): {e}")
                clear_vram()

    del pipe
    clear_vram()


def step_c_wav2lip_gfpgan(shots, work_dir, final_dir):
    w2l_dir = Path("/content/Wav2Lip")
    if not w2l_dir.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/Rudrabha/Wav2Lip.git", str(w2l_dir)], check=True)

    ckpt = w2l_dir / "checkpoints" / "wav2lip_gan.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        subprocess.run(["wget", "-q", "-O", str(ckpt),
                        "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth"], check=False)

    s3fd = w2l_dir / "face_detection" / "detection" / "sfd" / "s3fd.pth"
    s3fd.parent.mkdir(parents=True, exist_ok=True)
    if not s3fd.exists():
        subprocess.run(["wget", "-q", "-O", str(s3fd),
                        "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"], check=False)

    # Patch Wav2Lip librosa/numpy compatibility on modern Python 3.13 / NumPy 2.x
    for fname in ("audio.py", "inference.py"):
        fpath = w2l_dir / fname
        if fpath.exists():
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            txt = txt.replace("np.float)", "float)").replace("np.int)", "int)")
            if "librosa.filters.mel(hp.sample_rate" in txt:
                txt = txt.replace(
                    "librosa.filters.mel(hp.sample_rate, hp.n_fft, n_mels=hp.num_mels,\n                               fmin=hp.fmin, fmax=hp.fmax)",
                    "librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels, fmin=hp.fmin, fmax=hp.fmax)",
                )
            fpath.write_text(txt, encoding="utf-8")

    # Also patch face_detection sfd/detect.py np.int/np.float if present
    sfd_det = w2l_dir / "face_detection" / "detection" / "sfd" / "detect.py"
    if sfd_det.exists():
        t = sfd_det.read_text(encoding="utf-8", errors="ignore")
        sfd_det.write_text(t.replace("np.float", "float").replace("np.int", "int"), encoding="utf-8")

    face_helper = None
    gfp_model = None
    try:
        import torch
        import spandrel
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        gfp_ckpt = Path("/content/GFPGANv1.4.pth")
        if not gfp_ckpt.exists():
            subprocess.run(["wget", "-q", "-O", str(gfp_ckpt),
                            "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"], check=False)
        if gfp_ckpt.exists() and gfp_ckpt.stat().st_size > 1_000_000:
            gfp_model = spandrel.ModelLoader().load_from_file(str(gfp_ckpt)).model.eval().cuda()
            face_helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=torch.device("cuda"))
            print("GFPGAN (spandrel + facexlib) ready.")
    except Exception as e:
        print(f"GFPGAN skipped: {e}")

    print("[Step C] Running Wav2Lip + GFPGAN on closeup_dialogue clips...")
    for s in shots:
        sid = s["shot_id"]
        dest = final_dir / f"clip_{sid:02d}.mp4"
        raw_vid = Path(s["raw_video"])
        audio_mp3 = work_dir / f"shot_{sid:02d}.mp3"
        if not audio_mp3.exists():
            audio_mp3 = work_dir / "voice" / f"shot_{sid:02d}.mp3"

        if s.get("shot_type") == "closeup_dialogue" and ckpt.exists() and raw_vid.exists() and audio_mp3.exists():
            ls_out = work_dir / f"ls_{sid:02d}.mp4"
            r = subprocess.run(
                [sys.executable, str(w2l_dir / "inference.py"), "--checkpoint_path", str(ckpt),
                 "--face", str(raw_vid), "--audio", str(audio_mp3), "--outfile", str(ls_out),
                 "--resize_factor", "1", "--nosmooth"],
                cwd=str(w2l_dir), capture_output=True, text=True, timeout=240,
            )
            if r.returncode == 0 and ls_out.exists() and ls_out.stat().st_size > 10_000:
                if gfp_model is not None and face_helper is not None:
                    import cv2, numpy as np, torch
                    cap = cv2.VideoCapture(str(ls_out))
                    fps_v = cap.get(cv2.CAP_PROP_FPS) or 24.0
                    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (vw, vh))
                    while True:
                        ok, frm = cap.read()
                        if not ok:
                            break
                        face_helper.clean_all()
                        face_helper.read_image(frm)
                        face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
                        face_helper.align_warp_face()
                        for cropped_face in face_helper.cropped_faces:
                            t_in = torch.from_numpy(cropped_face[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0).cuda()
                            t_in = (t_in - 0.5) / 0.5
                            with torch.no_grad():
                                g_res = gfp_model(t_in)
                                out_t = g_res[0] if isinstance(g_res, tuple) else g_res
                            out_img = (out_t.squeeze(0).clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
                            out_bgr = (out_img[:, :, ::-1] * 255.0).clip(0, 255).astype(np.uint8)
                            face_helper.add_restored_face(out_bgr)
                        face_helper.get_inverse_affine(None)
                        restored = face_helper.paste_faces_to_input_image()
                        writer.write(restored if restored is not None else frm)
                    cap.release()
                    writer.release()
                    print(f"  Shot {sid:02d}: Wav2Lip + GFPGAN complete")
                    continue
                shutil.copy(ls_out, dest)
                print(f"  Shot {sid:02d}: Wav2Lip complete")
                continue
            else:
                print(f"  Shot {sid:02d} Wav2Lip fallback ({r.stderr[-250:]})")

        if raw_vid.exists():
            shutil.copy(raw_vid, dest)
            print(f"  Shot {sid:02d}: LTX-Video clip copied")
        else:
            shutil.copy(s["frame"], final_dir / f"shot_{sid:02d}.jpg")
            print(f"  Shot {sid:02d}: fallback frame copied")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/colab_work")
    ap.add_argument("--bundle", default="/content/colab_bundle.zip")
    ap.add_argument("--out-zip", default="/content/drive/MyDrive/PocketDramaStudio/rendered_clips.zip")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--skip-pip", action="store_true")
    args = ap.parse_args()

    if not args.skip_pip:
        _pip_install()

    if args.hf_token:
        from huggingface_hub import login
        login(token=args.hf_token, add_to_git_credential=False)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    bundle = Path(args.bundle)
    if bundle.exists():
        with zipfile.ZipFile(bundle, "r") as zf:
            zf.extractall(work)
        print(f"Extracted {bundle} -> {work}")

    sp = json.loads((work / "screenplay.json").read_text(encoding="utf-8"))
    shots = sp["shots"]
    ep = int(sp.get("episode_number", 1))

    frames_dir = work / "frames"
    raw_dir = work / "ltx_raw"
    final_dir = work / "final_clips"
    for d in (frames_dir, raw_dir, final_dir):
        d.mkdir(exist_ok=True)

    step_a_frames(shots, frames_dir, ep)
    step_b_ltx_video(shots, raw_dir)
    step_c_wav2lip_gfpgan(shots, work, final_dir)

    local_zip = work / "rendered_clips.zip"
    with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(final_dir.iterdir()):
            zf.write(p, arcname=p.name)
    print(f"Packaged {local_zip} ({local_zip.stat().st_size / (1024 * 1024):.1f} MB)")

    if args.out_zip:
        drive_zip = Path(args.out_zip)
        if drive_zip.parts[:3] != ("/", "content", "drive") or Path("/content/drive/MyDrive").exists():
            drive_zip.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(local_zip, drive_zip)
            print(f"Saved zip copy: {drive_zip}")


if __name__ == "__main__":
    main()
