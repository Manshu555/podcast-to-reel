"""Crop-trajectory builder — active-speaker scores -> a smooth 9:16 pan.

For landscape -> vertical we keep full height and slide a vertical window
horizontally (1-D pan), following whoever is speaking. Applies:
  - per-frame target = highest-scoring face centre,
  - switch hysteresis so the crop doesn't flip rapidly between speakers,
  - EMA smoothing + a pan-speed clamp so it never jitters,
  - fallbacks: low confidence -> most prominent face; no faces -> centre.
Emits keyframes consumed by render.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from ltr.pipeline.reframe.asd import SpeakingScore
from ltr.pipeline.reframe.faces import FaceBox


@dataclass
class CropKeyframe:
    t: float
    cx: float    # crop centre x, normalized 0..1
    cy: float    # crop centre y, normalized 0..1
    scale: float


def build_trajectory(
    times: list[float],
    faces: list[FaceBox],
    scores: list[SpeakingScore],
    *,
    frame_w: int,
    frame_h: int,
    switch_margin: float = 0.15,
    min_active: float = 0.05,
    ema: float = 0.25,
) -> list[CropKeyframe]:
    if not times or not faces:
        return []

    faces_by_frame: dict[int, list[FaceBox]] = {}
    for fb in faces:
        faces_by_frame.setdefault(fb.frame, []).append(fb)
    score_by: dict[tuple[int, int], float] = {(s.track_id, s.frame): s.prob for s in scores}

    raw: list[float] = []          # target centre x (pixels)
    current_tid: int | None = None
    last_cx = frame_w / 2.0
    for i in range(len(times)):
        present = faces_by_frame.get(i, [])
        if not present:
            raw.append(last_cx)
            continue
        # best by speaking score; fallback to largest face (prominence)
        best = max(present, key=lambda f: (score_by.get((f.track_id, i), 0.0), f.w * f.h))
        best_score = score_by.get((best.track_id, i), 0.0)
        cur_face = next((f for f in present if f.track_id == current_tid), None)
        cur_score = score_by.get((current_tid, i), 0.0) if cur_face else -1.0

        if cur_face is not None and best_score - cur_score <= switch_margin:
            target = cur_face                          # keep current (hysteresis)
        elif best_score >= min_active or cur_face is None:
            target, current_tid = best, best.track_id  # switch
        else:
            target = cur_face or best
        last_cx = target.cx
        raw.append(target.cx)

    smoothed = _smooth(raw, frame_w, ema)
    return [
        CropKeyframe(t=times[i], cx=smoothed[i] / frame_w, cy=0.5, scale=1.0)
        for i in range(len(times))
    ]


def _smooth(raw: list[float], frame_w: int, ema: float) -> list[float]:
    max_step = 0.06 * frame_w
    out: list[float] = []
    val = raw[0]
    for x in raw:
        val = (1 - ema) * val + ema * x
        if out:
            val = max(out[-1] - max_step, min(out[-1] + max_step, val))
        out.append(val)
    return out
