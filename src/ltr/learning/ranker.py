"""Learned ranker — blends with the heuristic, weight growing with data volume.

Trains a small scikit-learn regressor on cached features once enough labels exist.
Until then (or if loading fails), callers fall back to the heuristic score.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from ltr.config import get_settings
from ltr.learning.store import training_rows

MODEL_PATH = lambda: get_settings().models_dir / "ranker.pkl"  # noqa: E731
MIN_SAMPLES = 30


class Ranker:
    def __init__(self, model=None, feature_keys: list[str] | None = None, n_samples: int = 0) -> None:
        self.model = model
        self.feature_keys = feature_keys or []
        self.n_samples = n_samples

    # --- training ---------------------------------------------------------
    def train(self) -> bool:
        from sklearn.ensemble import GradientBoostingRegressor

        rows = training_rows()
        if len(rows) < MIN_SAMPLES:
            return False
        self.feature_keys = sorted(rows[0][0].keys())
        X = [[feat.get(k, 0.0) for k in self.feature_keys] for feat, _ in rows]
        y = [label for _, label in rows]
        self.model = GradientBoostingRegressor().fit(X, y)
        self.n_samples = len(rows)
        self.save()
        return True

    # --- inference --------------------------------------------------------
    def predict(self, features: dict) -> float:
        if self.model is None:
            raise RuntimeError("ranker not trained")
        x = [[features.get(k, 0.0) for k in self.feature_keys]]
        return float(self.model.predict(x)[0])

    def blend(self, heuristic: float, features: dict) -> float:
        """Blend heuristic + learned, weighting learned up as samples accumulate."""
        if self.model is None:
            return heuristic
        w = min(0.7, self.n_samples / 200.0)  # cap learned influence
        return round((1 - w) * heuristic + w * self.predict(features), 4)

    # --- persistence ------------------------------------------------------
    def save(self) -> None:
        p = MODEL_PATH()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({"model": self.model, "keys": self.feature_keys, "n": self.n_samples}, f)

    @classmethod
    def load(cls) -> "Ranker":
        p: Path = MODEL_PATH()
        if not p.exists():
            return cls()
        with open(p, "rb") as f:
            d = pickle.load(f)
        return cls(model=d["model"], feature_keys=d["keys"], n_samples=d["n"])
