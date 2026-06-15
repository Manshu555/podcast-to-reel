"""Stage [4] — transcript assembly + clip slicing helpers.

Merge ASR segments/words with diarization turns, attribute each segment to a
speaker, and expose helpers to slice a clip's words/text (rebased to the clip
start) for captions and copywriting. Serialized to transcript.json.
"""

from __future__ import annotations

from ltr.types import Segment, SpeakerTurn, Transcript, Word


def assemble(
    source: str,
    duration: float,
    segments: list[Segment],
    speakers: list[SpeakerTurn],
    *,
    language: str | None = None,
) -> Transcript:
    """Attribute speakers to segments (if available) and build the Transcript."""
    if speakers:
        _attribute_speakers(segments, speakers)
    return Transcript(
        source=source,
        duration=duration,
        language=language,
        segments=segments,
        speakers=speakers,
    )


def _attribute_speakers(segments: list[Segment], speakers: list[SpeakerTurn]) -> None:
    """Assign each segment the speaker whose turn overlaps it most."""
    for seg in segments:
        best, best_ov = None, 0.0
        for turn in speakers:
            ov = _overlap(seg.start, seg.end, turn.start, turn.end)
            if ov > best_ov:
                best, best_ov = turn.speaker, ov
        if best is not None:
            seg.speaker = best


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


# --- clip slicing -----------------------------------------------------------

def slice_words(transcript: Transcript, start: float, end: float) -> list[Word]:
    """Return words within [start, end], rebased so the clip begins at t=0."""
    out: list[Word] = []
    for seg in transcript.segments:
        for w in seg.words:
            if w.end > start and w.start < end:
                out.append(
                    Word(
                        text=w.text,
                        start=max(0.0, w.start - start),
                        end=max(0.0, min(w.end, end) - start),
                        prob=w.prob,
                    )
                )
    return out


def clip_text(transcript: Transcript, start: float, end: float) -> str:
    """Plain transcript text for a clip window (for the LLM copywriter)."""
    parts: list[str] = []
    for seg in transcript.segments:
        if seg.end > start and seg.start < end:
            speaker = f"{seg.speaker}: " if seg.speaker else ""
            parts.append(f"{speaker}{seg.text}")
    return "\n".join(parts).strip()


def dominant_speaker(transcript: Transcript, start: float, end: float) -> str | None:
    """Speaker with the most talk-time in [start, end], if diarized."""
    totals: dict[str, float] = {}
    for seg in transcript.segments:
        if seg.speaker and seg.end > start and seg.start < end:
            totals[seg.speaker] = totals.get(seg.speaker, 0.0) + _overlap(seg.start, seg.end, start, end)
    return max(totals, key=totals.get) if totals else None
