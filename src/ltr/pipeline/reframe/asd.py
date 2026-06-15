"""Active Speaker Detection.

Production target: fast-asd / LR-ASD (audio-visual sync) — vendored behind this
module. This v1 ships a dependency-free **stand-in** that estimates "who is
talking now" by correlating each tracked face's lip motion with short-time audio
energy, then weighting the per-frame mouth opening by that correlation and the
instantaneous loudness. It plugs into the same interface, so swapping in a real
ASD model later touches only this file. See approach.md stage [6].
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ltr.pipeline.reframe.faces import FaceBox
from ltr.pipeline.reframe.sampling import load_wav, normalize, rms_series


@dataclass
class SpeakingScore:
    track_id: int
    frame: int
    prob: float


def score_active_speakers(
    frames_count: int,
    times: list[float],
    wav_path: Path,
    faces: list[FaceBox],
    *,
    clip_start: float = 0.0,
    device: str = "cuda",
) -> list[SpeakingScore]:
    if not faces or not times:
        return []

    data, sr = load_wav(wav_path)
    abs_times = [clip_start + t for t in times]
    rms = normalize(rms_series(data, sr, abs_times))

    by_track: dict[int, dict[int, FaceBox]] = defaultdict(dict)
    for fb in faces:
        by_track[fb.track_id][fb.frame] = fb

    scores: list[SpeakingScore] = []
    for tid, fmap in by_track.items():
        series = np.array(
            [fmap[i].mouth_open if i in fmap else np.nan for i in range(len(times))],
            dtype=np.float32,
        )
        mouth_n = normalize(np.nan_to_num(series, nan=0.0))
        corr = _safe_corr(series, rms)
        weight = 0.4 + 0.6 * max(corr, 0.0)
        for i, fb in fmap.items():
            prob = float(np.clip(mouth_n[i] * weight * (0.3 + 0.7 * rms[i]), 0.0, 1.0))
            scores.append(SpeakingScore(tid, i, prob))
    return scores


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a)
    if mask.sum() < 3:
        return 0.0
    aa, bb = a[mask], b[mask]
    if np.std(aa) < 1e-6 or np.std(bb) < 1e-6:
        return 0.0
    return float(np.corrcoef(aa, bb)[0, 1])
