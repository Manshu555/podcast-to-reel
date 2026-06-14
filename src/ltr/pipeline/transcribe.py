"""Stage [2] — ASR with word-level timestamps (faster-whisper).

[M1] Load the model on GPU (int8_float16), transcribe the extracted WAV with
`word_timestamps=True`, and return Segments populated with Words. Unload the model
and free VRAM before the next stage (see approach.md section 2).
"""

from __future__ import annotations

from pathlib import Path

from ltr.types import Segment


def transcribe(wav_path: Path, *, model_name: str = "distil-large-v3", device: str = "cuda") -> list[Segment]:
    """Transcribe audio to segments with word-level timestamps.

    TODO[M1]: implement with faster_whisper.WhisperModel(...).transcribe(...).
    """
    raise NotImplementedError("M1: implement faster-whisper transcription")
