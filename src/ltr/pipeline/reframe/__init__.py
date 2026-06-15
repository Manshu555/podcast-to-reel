"""Stage [6] core — landscape -> vertical reframe.

sampling.py : decode clip frames + audio energy (shared)
faces.py    : detect + track faces (SCRFD + IoU tracker)
asd.py      : active speaker detection (lip-motion x audio-energy; fast-asd swap point)
crop.py     : build + smooth the 9:16 crop trajectory that follows the speaker

`compute_trajectory` runs the whole reframe for one clip window and returns crop
keyframes (or [] to signal "no faces -> centre crop").
"""

from __future__ import annotations

from pathlib import Path

from ltr.pipeline.reframe.asd import score_active_speakers
from ltr.pipeline.reframe.crop import CropKeyframe, build_trajectory
from ltr.pipeline.reframe.faces import detect_and_track
from ltr.pipeline.reframe.sampling import sample_frames

__all__ = ["CropKeyframe", "compute_trajectory"]


def compute_trajectory(
    video_path: Path,
    wav_path: Path,
    *,
    start: float,
    end: float,
    frame_w: int,
    frame_h: int,
    device: str = "cuda",
    fps: float = 5.0,
    app=None,
) -> list[CropKeyframe]:
    """Reframe one clip window -> smoothed 9:16 pan keyframes."""
    times, frames = sample_frames(video_path, start, end, fps=fps)
    if not frames:
        return []
    faces = detect_and_track(frames, device=device, app=app)
    scores = score_active_speakers(
        len(frames), times, wav_path, faces, clip_start=start, device=device
    )
    return build_trajectory(times, faces, scores, frame_w=frame_w, frame_h=frame_h)
