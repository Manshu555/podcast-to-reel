"""Stage [1] — ingest/probe and audio extraction (FFmpeg).

Functional: relies only on the installed FFmpeg/ffprobe, no ML deps.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


class MediaInfo(dict):
    """Lightweight probe result: duration, width, height, fps."""


def probe(path: Path) -> MediaInfo:
    """Return basic media info via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    info = MediaInfo(duration=float(data.get("format", {}).get("duration", 0.0)))
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            info["width"] = stream.get("width")
            info["height"] = stream.get("height")
            num, _, den = stream.get("avg_frame_rate", "0/1").partition("/")
            info["fps"] = float(num) / float(den) if den and float(den) else 0.0
            break
    return info


def extract_audio(path: Path, out_wav: Path, *, sample_rate: int = 16000) -> Path:
    """Extract 16 kHz mono PCM WAV for the audio models."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_wav
