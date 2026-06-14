"""Feature extraction for the ranker. Keep numeric, cheap, and stable."""

from __future__ import annotations

from ltr.types import Candidate, ClipType


def extract(c: Candidate) -> dict[str, float]:
    """Turn a candidate into a flat numeric feature dict (cached per clip)."""
    feats: dict[str, float] = {
        "engagement": c.engagement_score / 100.0,
        "duration": c.end - c.start,
        "hook_len": float(len(c.hook)),
        "n_tags": float(len(c.topic_tags)),
        "summary_len": float(len(c.summary)),
    }
    for t in ClipType:
        feats[f"type_{t.value}"] = 1.0 if c.clip_type == t else 0.0
    return feats
