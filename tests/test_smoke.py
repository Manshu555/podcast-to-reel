"""Smoke tests for the no-ML-deps spine: config, DB, heuristic scoring, features.

These run without torch/whisper/etc. (the heavy `ml` extra). The pipeline ML
stages have their own tests added per milestone.
"""

from __future__ import annotations

from ltr.config import Settings
from ltr.db import connect, init_db
from ltr.learning.features import extract
from ltr.pipeline.predict import heuristic_score
from ltr.types import Candidate, ClipType


def _candidate(**kw) -> Candidate:
    base = dict(start=10.0, end=55.0, summary="s", why_engaging="w", hook="h",
                clip_type=ClipType.STORY, engagement_score=80)
    base.update(kw)
    return Candidate(**base)


def test_db_init(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    with connect(db) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"jobs", "clips", "feedback", "metrics", "features"} <= names


def test_heuristic_score_range():
    s = Settings()
    score = heuristic_score(_candidate(), s)
    assert 0.0 <= score <= 1.0


def test_length_fit_prefers_sweet_spot():
    s = Settings()
    ideal = heuristic_score(_candidate(start=0, end=45), s)      # 45s -> ideal
    too_long = heuristic_score(_candidate(start=0, end=89), s)   # near max -> worse fit
    assert ideal >= too_long


def test_features_have_type_onehot():
    feats = extract(_candidate(clip_type=ClipType.FUNNY))
    assert feats["type_funny"] == 1.0
    assert feats["type_story"] == 0.0
    assert feats["engagement"] == 0.8
