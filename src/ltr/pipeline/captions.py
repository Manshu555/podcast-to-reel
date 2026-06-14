"""Captions — word-level animated ASS subtitles.

[M2] Build an .ass file with per-word highlight (karaoke) from the clip's words,
styled for the vertical safe area; render.py burns it via libass. Also emit a
plain .srt sidecar for platforms that accept uploaded captions.
"""

from __future__ import annotations

from pathlib import Path

from ltr.types import Word


def build_ass(words: list[Word], out_path: Path, *, video_w: int = 1080, video_h: int = 1920) -> Path:
    """Write an animated word-highlight .ass file. TODO[M2]."""
    raise NotImplementedError("M2: ASS word-highlight caption generation")


def build_srt(words: list[Word], out_path: Path) -> Path:
    """Write a plain .srt sidecar. TODO[M2]."""
    raise NotImplementedError("M2: SRT sidecar generation")
