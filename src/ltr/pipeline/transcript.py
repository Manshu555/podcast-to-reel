"""Stage [4] — transcript assembly.

Merge ASR segments/words with diarization turns, attribute each segment to a
speaker, and segment into sentences. Produces the `Transcript` that moment
selection and captions consume. Serialized to `data/work/<job>/transcript.json`.
"""

from __future__ import annotations

from ltr.types import Segment, SpeakerTurn, Transcript


def assemble(
    source: str,
    duration: float,
    segments: list[Segment],
    speakers: list[SpeakerTurn],
    *,
    language: str | None = None,
) -> Transcript:
    """Attribute speakers to segments and build the Transcript object.

    [M1] returns a single-speaker Transcript; [M6] fills speaker attribution by
    overlapping each segment/word with the diarization turns.
    """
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
    """Assign each segment the speaker whose turn overlaps it most. TODO[M6]."""
    raise NotImplementedError("M6: overlap-based speaker attribution")
