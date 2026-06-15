"""Stage [2] — ASR with word-level timestamps (faster-whisper).

Loads the model on GPU (int8_float16 for the 8 GB card), transcribes with
`word_timestamps=True` and Silero VAD, then frees VRAM before the next stage
(approach.md section 2). Returns Segments populated with Words.
"""

from __future__ import annotations

import gc
from pathlib import Path

from ltr.types import Segment, Word


def transcribe(
    wav_path: Path,
    *,
    model_name: str = "distil-large-v3",
    device: str = "cuda",
) -> list[Segment]:
    from faster_whisper import WhisperModel  # lazy import (heavy dep)

    compute_type = "int8_float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    try:
        seg_iter, _info = model.transcribe(
            str(wav_path),
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
        )
        segments: list[Segment] = []
        for i, seg in enumerate(seg_iter):
            words = [
                Word(text=w.word, start=float(w.start), end=float(w.end), prob=float(w.probability))
                for w in (seg.words or [])
                if w.start is not None and w.end is not None
            ]
            segments.append(
                Segment(id=i, start=float(seg.start), end=float(seg.end), text=seg.text.strip(), words=words)
            )
        return segments
    finally:
        _free(model)


def _free(model) -> None:
    del model
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch optional / no CUDA
        pass
