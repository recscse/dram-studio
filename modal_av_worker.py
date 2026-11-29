"""Modal audio/lip-sync worker: Indic Parler-TTS (Hindi voices) + LatentSync (lip-sync).

Deploy:  python -m modal deploy modal_av_worker.py

Separate app/images from modal_gpu_worker.py because both libraries pin their own
torch/transformers/diffusers versions.
  HindiTTS.speak([{text, description, seed}])        -> [wav bytes]
  LipSync.sync([{video_mp4, audio_wav, seed}])         -> [mp4 bytes]
"""
import io
import subprocess
import tempfile
from pathlib import Path

import modal

app = modal.App("drama-studio-av")
hf_cache = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
HF_SECRET = modal.Secret.from_name("huggingface-secret")

tts_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.5.1", "soundfile", "sentencepiece", "protobuf")
    .pip_install("git+https://github.com/huggingface/parler-tts.git")
    .pip_install("protobuf>=5.28")  # parler-tts pulls an old protobuf; tokenizers need runtime_version
)

LATENTSYNC = "/opt/LatentSync"
lipsync_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "clang")
    .run_commands(
        f"git clone --depth 1 https://github.com/bytedance/LatentSync.git {LATENTSYNC}",
        f"pip install -r {LATENTSYNC}/requirements.txt",
    )
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('ByteDance/LatentSync-1.6', local_dir='{LATENTSYNC}/checkpoints')\""
    )
)


@app.cls(gpu="L4", image=tts_image, timeout=1800, scaledown_window=60,
         volumes={"/root/.cache/huggingface": hf_cache}, secrets=[HF_SECRET])
class HindiTTS:
    @modal.enter()
    def load(self):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        name = "ai4bharat/indic-parler-tts"
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32).to("cuda")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.desc_tok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)

    @modal.method()
    def speak(self, items: list) -> list:
        import soundfile as sf
        import torch

        out = []
        for it in items:
            torch.manual_seed(int(it.get("seed", 0)) % (2**31))
            d = self.desc_tok(it["description"], return_tensors="pt").to("cuda")
            p = self.tok(it["text"], return_tensors="pt").to("cuda")
            gen = self.model.generate(
                input_ids=d.input_ids, attention_mask=d.attention_mask,
                prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
            )
            buf = io.BytesIO()
            sf.write(buf, gen.cpu().float().numpy().squeeze(), self.model.config.sampling_rate, format="WAV")
            out.append(buf.getvalue())
        return out


@app.cls(gpu="L40S", image=lipsync_image, timeout=3600, scaledown_window=60)
class LipSync:
    @modal.method()
    def sync(self, items: list) -> list:
        out = []
        for it in items:
            with tempfile.TemporaryDirectory() as td:
                t = Path(td)
                (t / "in.mp4").write_bytes(it["video_mp4"])
                (t / "in.wav").write_bytes(it["audio_wav"])
                cmd = [
                    "python", "-m", "scripts.inference",
                    "--unet_config_path", "configs/unet/stage2_512.yaml",
                    "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
                    "--inference_steps", "20", "--guidance_scale", "1.5", "--enable_deepcache",
                    "--seed", str(int(it.get("seed", 1247))),
                    "--video_path", str(t / "in.mp4"), "--audio_path", str(t / "in.wav"),
                    "--video_out_path", str(t / "out.mp4"),
                ]
                r = subprocess.run(cmd, cwd=LATENTSYNC, capture_output=True, text=True)
                res = t / "out.mp4"
                if r.returncode != 0 or not res.exists():
                    # No face found / failure: return None so the caller keeps the un-synced clip.
                    print("LatentSync failed:", r.stderr[-1500:])
                    out.append(None)
                else:
                    out.append(res.read_bytes())
        return out
