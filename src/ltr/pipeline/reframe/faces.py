"""Face detection + tracking (InsightFace SCRFD + ByteTrack).

[M3] Detect faces per sampled frame and link them into stable tracklets so each
person keeps a consistent id across the clip.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FaceBox:
    track_id: int
    frame: int
    x: float
    y: float
    w: float
    h: float
    score: float


def detect_and_track(frames_dir: str, *, device: str = "cuda") -> list[FaceBox]:
    """Return per-frame tracked face boxes. TODO[M3]."""
    raise NotImplementedError("M3: SCRFD detection + ByteTrack")
