"""Stage [7] — performance prediction.

Phase A (here): a transparent heuristic score from clip features.
Phase B (learning/ranker.py): blend in a learned model as feedback accrues.
See approach.md section 4, stage [7] and section 9.
"""

from __future__ import annotations

from ltr.config import Settings, get_settings
from ltr.types import Candidate

# Clip types that tend to travel well on short-form, used as a mild prior.
_TYPE_PRIOR = {
    "hot_take": 1.0,
    "emotional": 0.95,
    "funny": 0.95,
    "story": 0.9,
    "data_insight": 0.85,
    "qa": 0.8,
    "how_to": 0.85,
}


def heuristic_score(c: Candidate, settings: Settings | None = None) -> float:
    """Return a 0-1 cold-start score blending the LLM engagement, type prior, and length fit."""
    s = settings or get_settings()
    engagement = c.engagement_score / 100.0
    type_prior = _TYPE_PRIOR.get(c.clip_type.value, 0.85)
    length_fit = _length_fit(c.end - c.start, s)
    return round(0.6 * engagement + 0.25 * type_prior + 0.15 * length_fit, 4)


def _length_fit(duration: float, s: Settings) -> float:
    """1.0 around the 30-60s sweet spot, tapering toward the configured bounds."""
    ideal_lo, ideal_hi = 30.0, 60.0
    if ideal_lo <= duration <= ideal_hi:
        return 1.0
    if duration < ideal_lo:
        return max(0.0, (duration - s.clip_min_sec) / max(1e-6, ideal_lo - s.clip_min_sec))
    return max(0.0, (s.clip_max_sec - duration) / max(1e-6, s.clip_max_sec - ideal_hi))
