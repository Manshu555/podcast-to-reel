"""Crop-trajectory builder — turn active-speaker scores into a smooth 9:16 path.

[M3] Pick the active speaker per frame, build a target-center timeline, then
smooth it (EMA/Kalman) with hysteresis + a pan-speed clamp so the crop neither
jitters nor flips rapidly between speakers. Handles fallbacks:
  - low ASD confidence -> most prominent/frontal face
  - no face / b-roll    -> saliency or center crop
  - speaker off-screen  -> hold last-known position
Emits crop keyframes consumed by render.py.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CropKeyframe:
    t: float
    cx: float  # crop center x (0-1)
    cy: float  # crop center y (0-1)
    scale: float


def build_trajectory(
    faces, scores, *, frame_w: int, frame_h: int, target_ratio: float = 9 / 16
) -> list[CropKeyframe]:
    """Build a smoothed crop path that follows the active speaker. TODO[M3]."""
    raise NotImplementedError("M3: active-speaker crop trajectory + smoothing")
