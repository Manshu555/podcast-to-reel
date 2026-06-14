"""Active Speaker Detection (fast-asd primary, LR-ASD upgrade).

[M3] Given tracked faces + the audio, score each face's probability of speaking
per frame using audio-visual sync. This is the heart of the "landscape -> reel"
reframe: it answers "who is talking right now?" so the crop follows them.

Wrapped behind this module so the underlying model can be swapped without
touching the crop logic.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpeakingScore:
    track_id: int
    frame: int
    prob: float


def score_active_speakers(
    frames_dir: str, wav_path: str, faces, *, device: str = "cuda"
) -> list[SpeakingScore]:
    """Per-face, per-frame speaking probability. TODO[M3]."""
    raise NotImplementedError("M3: fast-asd / LR-ASD active speaker scoring")
