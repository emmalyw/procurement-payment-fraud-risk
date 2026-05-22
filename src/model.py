"""Improved lightweight machine-learning model."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Build the improved tabular model."""
    model = RandomForestClassifier(
        n_estimators=40,
        max_depth=6,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("model", model),
        ]
    )
