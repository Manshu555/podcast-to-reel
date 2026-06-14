"""Stage [5] — moment selection (LLM map -> reduce).

Functional spine for [M2]: chunk the transcript, ask the LLM for candidates per
chunk, then reduce to a ranked, deduped, length-bounded shortlist. Boundary
snapping to sentences/VAD pauses is refined later.
"""

from __future__ import annotations

import json

from ltr.config import Settings, get_settings
from ltr.llm import complete_json
from ltr.llm.prompts import moments_map_messages, moments_reduce_messages
from ltr.types import Candidate, Transcript


def select_moments(transcript: Transcript, settings: Settings | None = None) -> list[Candidate]:
    s = settings or get_settings()
    chunks = _chunk_transcript(transcript)

    raw: list[dict] = []
    for chunk in chunks:
        result = complete_json(
            moments_map_messages(chunk, min_sec=s.clip_min_sec, max_sec=s.clip_max_sec),
            quality=True,
        )
        raw.extend(result.get("candidates", []))

    reduced = complete_json(
        moments_reduce_messages(
            json.dumps(raw),
            min_sec=s.clip_min_sec,
            max_sec=s.clip_max_sec,
            max_clips=s.max_clips,
        ),
        quality=True,
    )

    candidates = [Candidate(**c) for c in reduced.get("clips", [])]
    return [c for c in candidates if _within_bounds(c, s)][: s.max_clips]


def _within_bounds(c: Candidate, s: Settings) -> bool:
    dur = c.end - c.start
    return s.clip_min_sec <= dur <= s.clip_max_sec


def _format_segment(seg) -> str:
    speaker = f"{seg.speaker}: " if seg.speaker else ""
    return f"[{seg.start:.1f}-{seg.end:.1f}] {speaker}{seg.text}"


def _chunk_transcript(transcript: Transcript, *, window_sec: float = 600, overlap_sec: float = 60) -> list[str]:
    """Split into overlapping time windows of timestamped lines."""
    lines = [_format_segment(seg) for seg in transcript.segments]
    if not transcript.segments:
        return []

    chunks: list[str] = []
    start = 0.0
    end_time = transcript.duration
    while start < end_time:
        stop = start + window_sec
        window = [
            _format_segment(seg)
            for seg in transcript.segments
            if seg.start >= start and seg.start < stop
        ]
        if window:
            chunks.append("\n".join(window))
        start = stop - overlap_sec
    return chunks or ["\n".join(lines)]
