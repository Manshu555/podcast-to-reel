"""Stage [3] — speaker diarization (pyannote.audio).

[M6] Run the pyannote pipeline (needs HF_TOKEN) to get speaker turns. Degrades
gracefully: if unavailable, return an empty list and the rest of the pipeline
assumes a single speaker (see approach.md section 4, stage [3]).
"""

from __future__ import annotations

from pathlib import Path

from ltr.types import SpeakerTurn


def diarize(wav_path: Path, *, hf_token: str | None = None, device: str = "cuda") -> list[SpeakerTurn]:
    """Return speaker turns, or [] if diarization is unavailable.

    TODO[M6]: implement with pyannote.audio Pipeline.from_pretrained(...).
    """
    raise NotImplementedError("M6: implement pyannote diarization")
