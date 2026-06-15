"""Stage [3] — speaker diarization (pyannote.audio).

Runs pyannote (needs HF_TOKEN + accepted model terms) to get speaker turns.
Degrades gracefully: any failure (no token, no GPU, model not accepted) returns
[] so the rest of the pipeline proceeds with a single-speaker assumption and the
reframe relies on ASD alone (approach.md section 4, stage [3]).
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

from ltr.types import SpeakerTurn

_MODEL = "pyannote/speaker-diarization-3.1"


def diarize(wav_path: Path, *, hf_token: str | None = None, device: str = "cuda") -> list[SpeakerTurn]:
    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        return []
    pipeline = None
    try:
        from pyannote.audio import Pipeline  # lazy import (heavy dep)

        pipeline = Pipeline.from_pretrained(_MODEL, use_auth_token=token)
        if device == "cuda":
            try:
                import torch

                pipeline.to(torch.device("cuda"))
            except Exception:  # pragma: no cover
                pass

        annotation = pipeline(str(wav_path))
        turns = [
            SpeakerTurn(speaker=str(label), start=float(seg.start), end=float(seg.end))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        return sorted(turns, key=lambda t: t.start)
    except Exception:  # pragma: no cover - graceful degradation
        return []
    finally:
        if pipeline is not None:
            del pipeline
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
