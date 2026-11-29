"""Modal T4 (16GB VRAM) serverless GPU worker: RealVisXL_V5.0 + LTX-Video + Wav2Lip."""
import gc
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import modal

app = modal.App("pocket-drama-gpu")
hf_cache = modal.Volume.from_name("hf-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "wget", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision",
        "diffusers>=0.32.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
        "imageio-ffmpeg",
        "opencv-python-headless",
        "librosa==0.9.2",
        "scipy",
        "gfpgan",
        "facexlib",
        "Pillow",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git /opt/Wav2Lip",
        "mkdir -p /opt/Wav2Lip/checkpoints /opt/Wav2Lip/face_detection/detection/sfd",
        "wget -q -O /opt/Wav2Lip/checkpoints/wav2lip_gan.pth "
        "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth",
        "wget -q -O /opt/Wav2Lip/face_detection/detection/sfd/s3fd.pth "
        "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
    )
)


@app.cls(
    gpu="T4",
    image=image,
    timeout=600,
    scaledown_window=60,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class SceneRenderer:
    @modal.enter()
    def load_models(self):
        import torch
        from diffusers import (
            DPMSolverMultistepScheduler,
            DiffusionPipeline,
            LTXImageToVideoPipeline,
        )

        self.pipe_img = DiffusionPipeline.from_pretrained(
            "SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, variant="fp16"
        )
        self.pipe_img.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe_img.scheduler.config, use_karras_sigmas=True
        )
        self.pipe_img.enable_model_cpu_offload()

        self.pipe_vid = LTXImageToVideoPipeline.from_pretrained(
            "Lightricks/LTX-Video", torch_dtype=torch.float16
        )
        self.pipe_vid.enable_sequential_cpu_offload()
        self.pipe_vid.vae.enable_tiling()

    @modal.method()
    def render_scene_video(
        self,
        visual_prompt: str,
        motion_prompt: str,
        audio_bytes: Optional[bytes] = None,
        is_closeup: bool = False,
        width: int = 512,
        height: int = 896,
        duration: float = 5.0,
        seed: int = 42,
    ) -> bytes:
        import torch
        from diffusers.utils import export_to_video
        from PIL import Image

        neg = (
            "static image, blurry, distorted face, extra fingers, watermark, text, "
            "signs, airbrushed, plastic skin"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_jpg = tmp / "ref.jpg"
            raw_mp4 = tmp / "raw.mp4"
            loop_mp4 = tmp / "loop.mp4"
            out_mp4 = tmp / "final.mp4"

            # Step A: Generate 512x896 starting frame with RealVisXL_V5.0 (FP16)
            gen_img = torch.Generator("cpu").manual_seed(seed)
            img = self.pipe_img(
                prompt=visual_prompt,
                negative_prompt=neg,
                width=512,
                height=896,
                num_inference_steps=24,
                guidance_scale=5.5,
                generator=gen_img,
            ).images[0]
            img.save(ref_jpg, quality=95)
            gc.collect()
            torch.cuda.empty_cache()

            # Step B: Animate frame at 384x672, 49 frames @ 24fps (<7GB VRAM on T4)
            init_im = Image.open(ref_jpg).convert("RGB").resize((384, 672), Image.Resampling.LANCZOS)
            frontal_cue = (
                "character facing mostly toward camera, natural blinking, subtle head nods, "
                if is_closeup
                else ""
            )
            full_prompt = f"{frontal_cue}{motion_prompt}, {visual_prompt[:140]}".strip(", ")
            gen_vid = torch.Generator("cpu").manual_seed(seed)
            frames = self.pipe_vid(
                image=init_im,
                prompt=full_prompt,
                negative_prompt=neg,
                width=384,
                height=672,
                num_frames=49,
                num_inference_steps=22,
                guidance_scale=3.5,
                generator=gen_vid,
            ).frames[0]
            export_to_video(frames, str(raw_mp4), fps=24)
            gc.collect()
            torch.cuda.empty_cache()

            # Ping-pong loop to match exact audio duration
            pp_mp4 = tmp / "pingpong.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(raw_mp4),
                    "-filter_complex", "[0:v]reverse[r];[0:v][r]concat=n=2:v=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    str(pp_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", "-i", str(pp_mp4),
                    "-t", f"{max(2.0, float(duration)):.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    str(loop_mp4),
                ],
                check=True,
            )

            # Step C: Lip-sync closeup dialogue shots via Wav2Lip
            if is_closeup and audio_bytes:
                aud_path = tmp / "audio.mp3"
                aud_path.write_bytes(audio_bytes)
                cmd = [
                    "python",
                    "/opt/Wav2Lip/inference.py",
                    "--checkpoint_path",
                    "/opt/Wav2Lip/checkpoints/wav2lip_gan.pth",
                    "--face",
                    str(loop_mp4),
                    "--audio",
                    str(aud_path),
                    "--outfile",
                    str(out_mp4),
                    "--nosmooth",
                ]
                r = subprocess.run(cmd, cwd="/opt/Wav2Lip", capture_output=True, text=True)
                if r.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 10_000:
                    try:
                        import cv2
                        from gfpgan import GFPGANer

                        restorer = GFPGANer(
                            model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
                            upscale=1,
                            arch="clean",
                            channel_multiplier=2,
                            bg_upsampler=None,
                        )
                        gfp_mp4 = tmp / "gfpgan.mp4"
                        cap = cv2.VideoCapture(str(out_mp4))
                        fps_v = cap.get(cv2.CAP_PROP_FPS) or 24.0
                        w_v = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h_v = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        writer = cv2.VideoWriter(
                            str(gfp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (w_v, h_v)
                        )
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            _, _, restored = restorer.enhance(
                                frame, has_aligned=False, only_center_face=False, paste_back=True, weight=0.8
                            )
                            writer.write(restored)
                        cap.release()
                        writer.release()
                        if gfp_mp4.exists() and gfp_mp4.stat().st_size > 10_000:
                            return gfp_mp4.read_bytes()
                    except Exception:
                        pass
                    return out_mp4.read_bytes()

            return loop_mp4.read_bytes()
