"""Shared media sampling for the reframe stage: frames + audio energy.

Decodes a clip window once into a handful of frames (a few fps is enough to track
who's speaking) and reads the 16 kHz WAV with the stdlib `wave` module so no extra
audio dependency is needed.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def sample_frames(video_path: Path, start: float, end: float, *, fps: float = 5.0):
    """Return (times_rel, frames) sampled across [start, end].

    times_rel are clip-relative seconds (start at 0); frames are BGR ndarrays.
    """
    import cv2  # lazy import

    cap = cv2.VideoCapture(str(video_path))
    times: list[float] = []
    frames: list[np.ndarray] = []
    t = start
    step = 1.0 / fps
    while t < end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        times.append(round(t - start, 3))
        frames.append(frame)
        t += step
    cap.release()
    return times, frames


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return data, sr


def rms_series(data: np.ndarray, sr: int, abs_times, *, win: float = 0.12) -> np.ndarray:
    """Short-time RMS energy sampled at each absolute time (seconds)."""
    half = max(1, int(win * sr / 2))
    out = np.zeros(len(abs_times), dtype=np.float32)
    for i, t in enumerate(abs_times):
        c = int(t * sr)
        seg = data[max(0, c - half): c + half]
        out[i] = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
    return out


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi - lo < 1e-6:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)
