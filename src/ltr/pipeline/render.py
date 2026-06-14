"""Stage [6] render — assemble the final vertical clip with FFmpeg + NVENC.

[M2] cut the time range and burn captions (no reframe yet).
[M3] apply the crop trajectory (crop+scale to 1080x1920) following the speaker.
[M4] generate a thumbnail and per-platform variants.

Uses h264_nvenc for fast GPU encoding (approach.md section 2).
"""

from __future__ import annotations

from pathlib import Path

from ltr.pipeline.reframe.crop import CropKeyframe


def render_clip(
    source: Path,
    out_path: Path,
    *,
    start: float,
    end: float,
    crop_path: list[CropKeyframe] | None = None,
    ass_path: Path | None = None,
) -> Path:
    """Render one vertical clip. TODO[M2 cut+captions, M3 crop trajectory]."""
    raise NotImplementedError("M2/M3: FFmpeg cut + caption burn + crop trajectory")


def make_thumbnail(clip_path: Path, out_path: Path, *, at: float = 0.5) -> Path:
    """Grab a representative frame as the clip thumbnail. TODO[M4]."""
    raise NotImplementedError("M4: thumbnail extraction")
