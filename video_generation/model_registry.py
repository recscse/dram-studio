"""Model registry and graceful hardware-aware model selection."""
from typing import Dict, List, Optional
from pydantic import BaseModel


class ModelSpec(BaseModel):
    model_id: str
    family: str  # "ltx", "wan21", "wan22", "ltx2", "veo"
    supports_t2v: bool = True
    supports_i2v: bool = True
    supports_audio: bool = False
    min_vram_gb: float
    recommended_width: int = 512
    recommended_height: int = 896
    recommended_fps: int = 24
    notes: str = ""


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "Lightricks/LTX-Video": ModelSpec(
        model_id="Lightricks/LTX-Video",
        family="ltx",
        supports_t2v=True,
        supports_i2v=True,
        min_vram_gb=12.0,
        recommended_width=512,
        recommended_height=896,
        recommended_fps=24,
        notes="Fits Colab T4 (16GB) with bfloat16/float16, VAE tiling, and CPU offload.",
    ),
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": ModelSpec(
        model_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        family="wan21",
        supports_t2v=True,
        supports_i2v=False,
        min_vram_gb=8.0,
        recommended_width=480,
        recommended_height=832,
        recommended_fps=16,
        notes="Lightweight Wan 2.1 1.3B T2V; fits 8-16GB GPUs.",
    ),
    "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers": ModelSpec(
        model_id="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        family="wan21",
        supports_t2v=False,
        supports_i2v=True,
        min_vram_gb=24.0,
        recommended_width=480,
        recommended_height=832,
        recommended_fps=16,
        notes="High-quality Wan 2.1 14B I2V; requires A100/L4 (24GB+).",
    ),
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ModelSpec(
        model_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        family="wan22",
        supports_t2v=True,
        supports_i2v=True,
        min_vram_gb=16.0,
        recommended_width=512,
        recommended_height=896,
        recommended_fps=24,
        notes="Wan 2.2 5B unified T2V/I2V; requires >=16GB VRAM with CPU offload.",
    ),
    "Lightricks/LTX-2": ModelSpec(
        model_id="Lightricks/LTX-2",
        family="ltx2",
        supports_t2v=True,
        supports_i2v=True,
        supports_audio=True,
        min_vram_gb=24.0,
        recommended_width=512,
        recommended_height=896,
        recommended_fps=24,
        notes="Joint audio-video generation; requires >=24GB VRAM.",
    ),
}


def select_compatible_model(
    available_vram_gb: float,
    require_i2v: bool = True,
    preferred_family: Optional[str] = None,
) -> ModelSpec:
    """Select the best model that fits within available_vram_gb."""
    candidates: List[ModelSpec] = [
        spec
        for spec in MODEL_REGISTRY.values()
        if spec.min_vram_gb <= available_vram_gb
        and (not require_i2v or spec.supports_i2v)
    ]
    if not candidates:
        raise RuntimeError(
            f"No registered video model fits in {available_vram_gb:.1f} GB VRAM "
            f"(require_i2v={require_i2v}). Minimum required: 8.0 GB (T2V) or 12.0 GB (I2V)."
        )
    if preferred_family:
        fam_matches = [c for c in candidates if c.family == preferred_family]
        if fam_matches:
            return sorted(fam_matches, key=lambda c: c.min_vram_gb, reverse=True)[0]
    return sorted(candidates, key=lambda c: c.min_vram_gb, reverse=True)[0]
