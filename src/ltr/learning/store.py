"""Feedback + metrics logging (SQLite). Feeds the ranker."""

from __future__ import annotations

import json

from ltr.config import get_settings
from ltr.db import connect


def log_feedback(
    clip_id: str,
    *,
    kept: bool | None = None,
    rating: int | None = None,
    edited_title: str | None = None,
    notes: str | None = None,
) -> None:
    with connect(get_settings().db_path) as conn:
        conn.execute(
            """INSERT INTO feedback (clip_id, user_rating, kept, edited_title, notes)
               VALUES (?, ?, ?, ?, ?)""",
            (clip_id, rating, None if kept is None else int(kept), edited_title, notes),
        )
        conn.commit()


def log_metrics(clip_id: str, platform: str, **counts: int | float) -> None:
    with connect(get_settings().db_path) as conn:
        conn.execute(
            """INSERT INTO metrics (clip_id, platform, views, retention_pct, likes, shares, comments)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                clip_id, platform,
                counts.get("views"), counts.get("retention_pct"),
                counts.get("likes"), counts.get("shares"), counts.get("comments"),
            ),
        )
        conn.commit()


def save_features(clip_id: str, features: dict) -> None:
    with connect(get_settings().db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO features (clip_id, feature_json) VALUES (?, ?)",
            (clip_id, json.dumps(features)),
        )
        conn.commit()


def training_rows() -> list[tuple[dict, float]]:
    """Return (features, label) rows where a label (kept / retention) exists."""
    with connect(get_settings().db_path) as conn:
        rows = conn.execute(
            """SELECT f.feature_json AS feat,
                      fb.kept AS kept,
                      (SELECT AVG(retention_pct) FROM metrics m WHERE m.clip_id = f.clip_id) AS ret
               FROM features f
               LEFT JOIN feedback fb ON fb.clip_id = f.clip_id
               WHERE fb.kept IS NOT NULL OR EXISTS
                     (SELECT 1 FROM metrics m WHERE m.clip_id = f.clip_id)"""
        ).fetchall()
    out: list[tuple[dict, float]] = []
    for r in rows:
        label = r["ret"] / 100.0 if r["ret"] is not None else float(r["kept"] or 0)
        out.append((json.loads(r["feat"]), label))
    return out
