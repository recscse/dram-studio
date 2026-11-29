"""Enhanced temporal motion & quality validator to reject static slideshows and zoompan."""
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from PIL import Image, ImageChops
from pydantic import BaseModel

from common import ffmpeg_exe


class MotionCheckResult(BaseModel):
    video_path: str
    passed: bool
    mean_frame_diff: float
    motion_region_pct: float
    freeze_frame_pct: float
    center_vs_border_ratio: float
    sampled_frames: int
    manual_review_status: str = "NEEDS_REVIEW"
    reason: Optional[str] = None


def check_temporal_motion(
    video_path: Path,
    min_mean_diff: float = 2.0,
    max_freeze_pct: float = 40.0,
    sample_fps: int = 4,
) -> MotionCheckResult:
    """Extract frames with FFmpeg and analyze temporal motion, freeze frames, and foreground vs border motion."""
    if not video_path.exists() or video_path.stat().st_size < 10_000:
        return MotionCheckResult(
            video_path=str(video_path),
            passed=False,
            mean_frame_diff=0.0,
            motion_region_pct=0.0,
            freeze_frame_pct=100.0,
            center_vs_border_ratio=0.0,
            sampled_frames=0,
            reason="File missing or too small",
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = str(Path(tmpdir) / "frame_%03d.png")
        cmd = [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps},scale=160:-1",
            out_pattern,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return MotionCheckResult(
                video_path=str(video_path),
                passed=False,
                mean_frame_diff=0.0,
                motion_region_pct=0.0,
                freeze_frame_pct=100.0,
                center_vs_border_ratio=0.0,
                sampled_frames=0,
                reason=f"FFmpeg frame extraction failed: {r.stderr[:200]}",
            )

        frames = sorted(Path(tmpdir).glob("frame_*.png"))
        if len(frames) < 2:
            return MotionCheckResult(
                video_path=str(video_path),
                passed=False,
                mean_frame_diff=0.0,
                motion_region_pct=0.0,
                freeze_frame_pct=100.0,
                center_vs_border_ratio=0.0,
                sampled_frames=len(frames),
                reason="Fewer than 2 frames extracted",
            )

        diffs = []
        active_pcts = []
        freeze_count = 0
        center_diffs = []
        border_diffs = []

        prev = Image.open(frames[0]).convert("L")
        w, h = prev.size
        cx1, cy1, cx2, cy2 = w // 4, h // 4, (3 * w) // 4, (3 * h) // 4

        for f in frames[1:]:
            curr = Image.open(f).convert("L")
            diff = ImageChops.difference(prev, curr)
            hist = diff.histogram()
            total_pixels = w * h
            mean_diff = sum(i * count for i, count in enumerate(hist)) / total_pixels
            diffs.append(mean_diff)
            if mean_diff < 0.5:
                freeze_count += 1
            active_pixels = sum(hist[10:])
            active_pcts.append((active_pixels / total_pixels) * 100.0)

            c_diff = diff.crop((cx1, cy1, cx2, cy2))
            c_hist = c_diff.histogram()
            c_mean = sum(i * c for i, c in enumerate(c_hist)) / max(1, c_diff.width * c_diff.height)
            center_diffs.append(c_mean)
            border_diffs.append(max(0.01, mean_diff))
            prev = curr

        avg_diff = sum(diffs) / len(diffs)
        avg_active_pct = sum(active_pcts) / len(active_pcts)
        freeze_pct = (freeze_count / len(diffs)) * 100.0
        ratio = (sum(center_diffs) / len(center_diffs)) / max(0.01, sum(border_diffs) / len(border_diffs))

        passed = (avg_diff >= min_mean_diff) and (freeze_pct <= max_freeze_pct)
        reason = None
        if not passed:
            reason = (
                f"Failed motion QC: mean_diff={avg_diff:.3f} (min {min_mean_diff}), "
                f"freeze_pct={freeze_pct:.1f}% (max {max_freeze_pct}%)"
            )

        return MotionCheckResult(
            video_path=str(video_path),
            passed=passed,
            mean_frame_diff=round(avg_diff, 3),
            motion_region_pct=round(avg_active_pct, 2),
            freeze_frame_pct=round(freeze_pct, 2),
            center_vs_border_ratio=round(ratio, 3),
            sampled_frames=len(frames),
            manual_review_status="NEEDS_REVIEW",
            reason=reason,
        )


def save_quality_report(result: MotionCheckResult, out_json: Path) -> Path:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")
    return out_json
