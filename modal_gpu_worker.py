"""Modal GPU worker: character portraits, identity-locked keyframes, Wan 2.2 image-to-video.

Deploy:  modal deploy modal_gpu_worker.py          (GPU type via env MODAL_GPU, default L40S)

All methods are batch calls so the models load once per episode (cheap on the free credit):
  make_portraits([{prompt, seed}])                      -> [jpg bytes]
  make_keyframes([{prompt, ref_jpg, seed}], w, h, scale) -> [jpg bytes]
  animate([{image_jpg, prompt, seed, seconds}], w, h)     -> [mp4 bytes]
"""
import io
import os
import tempfile
from pathlib import Path

import modal

APP_NAME = os.environ.get("MODAL_APP", "drama-studio-gpu")
GPU = os.environ.get("MODAL_GPU", "L40S")
IMAGE_MODEL = "SG161222/RealVisXL_V5.0"
VIDEO_MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
NEGATIVE = ("blurry, distorted face, deformed, extra fingers, extra limbs, watermark, text, signs, "
            "logo, airbrushed, plastic skin, cartoon, lowres, static image, turning away from camera, looking down, "
            "face hidden, back of head, head leaving frame, morphing face")

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("hf-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "diffusers>=0.35.0",
        "transformers>=4.49.0",
        "accelerate>=1.2.0",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "protobuf",
        "huggingface_hub",
        "imageio",
        "imageio-ffmpeg",
        "Pillow",
    )
)


def _jpg(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@app.cls(
    gpu=GPU,
    image=image,
    timeout=3600,
    scaledown_window=60,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class StudioRenderer:
    @modal.enter()
    def load_models(self):
        import torch
        from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler, WanImageToVideoPipeline
        from transformers import CLIPVisionModelWithProjection

        encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16)
        self.sdxl = DiffusionPipeline.from_pretrained(
            IMAGE_MODEL, torch_dtype=torch.float16, variant="fp16", image_encoder=encoder).to("cuda")
        self.sdxl.scheduler = DPMSolverMultistepScheduler.from_config(
            self.sdxl.scheduler.config, use_karras_sigmas=True)
        # Face-identity adapter: the character's portrait conditions every keyframe.
        self.sdxl.load_ip_adapter(
            "h94/IP-Adapter", subfolder="sdxl_models",
            weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors")

        self.wan = WanImageToVideoPipeline.from_pretrained(VIDEO_MODEL, torch_dtype=torch.bfloat16).to("cuda")
        self.wan.vae.enable_tiling()

    def _sdxl(self, prompt, seed, w, h, ref=None, scale=0.0):
        import torch
        from PIL import Image

        self.sdxl.set_ip_adapter_scale(scale if ref is not None else 0.0)
        ref_img = ref if ref is not None else Image.new("RGB", (224, 224), (128, 128, 128))
        return self.sdxl(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            ip_adapter_image=ref_img,
            width=w,
            height=h,
            num_inference_steps=28,
            guidance_scale=5.0,
            generator=torch.Generator("cuda").manual_seed(int(seed) % (2**31)),
        ).images[0]

    @modal.method()
    def make_portraits(self, items: list) -> list:
        """One neutral, front-facing reference portrait per character (fixed seed)."""
        out = []
        for it in items:
            prompt = (f"head and shoulders portrait photo, facing camera, neutral expression, even soft light, "
                      f"plain background, {it['prompt']}, sharp focus, natural skin texture")
            out.append(_jpg(self._sdxl(prompt, it["seed"], 832, 1024)))
        return out

    @modal.method()
    def make_keyframes(self, items: list, width: int, height: int, scale: float = 0.6) -> list:
        from PIL import Image

        out = []
        for it in items:
            ref = Image.open(io.BytesIO(it["ref_jpg"])).convert("RGB") if it.get("ref_jpg") else None
            out.append(_jpg(self._sdxl(it["prompt"], it["seed"], width, height, ref, scale)))
        return out

    @modal.method()
    def animate(self, items: list, width: int, height: int, fps: int = 24) -> list:
        """Real motion (no ping-pong loop): Wan 2.2 TI2V-5B image-to-video, up to ~5 s per clip."""
        import torch
        from diffusers.utils import export_to_video
        from PIL import Image

        out = []
        for it in items:
            init = Image.open(io.BytesIO(it["image_jpg"])).convert("RGB").resize(
                (width, height), Image.Resampling.LANCZOS)
            frames_wanted = int(round(float(it.get("seconds", 5.0)) * fps))
            num_frames = max(17, min(121, (frames_wanted // 4) * 4 + 1))  # Wan needs 4k+1 frames
            frames = self.wan(
                image=init,
                prompt=it["prompt"],
                negative_prompt=NEGATIVE,
                width=width,
                height=height,
                num_frames=num_frames,
                num_inference_steps=30,
                guidance_scale=5.0,
                generator=torch.Generator("cuda").manual_seed(int(it["seed"]) % (2**31)),
            ).frames[0]
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "clip.mp4"
                export_to_video(frames, str(path), fps=fps)
                out.append(path.read_bytes())
            torch.cuda.empty_cache()
        return out
