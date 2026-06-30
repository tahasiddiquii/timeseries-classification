"""Candidate classifiers — baselines first, then two real approaches.

- ``majority``: predicts the most frequent class. If you can't beat this, you have nothing.
- ``knn_dtw``: 1-NN with Dynamic Time Warping — the classic, hard-to-beat TSC baseline.
- ``summary_rf``: extract summary statistics per series, then a random forest — the simple
  feature-based approach.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.classification.dummy import DummyClassifier
from sktime.classification.feature_based import SummaryClassifier

from ts_classification.config import Settings

MAJORITY = "majority"


def build_classifiers(settings: Settings | None = None) -> dict[str, object]:
    settings = settings or Settings()
    return {
        MAJORITY: DummyClassifier(strategy="prior"),
        "knn_dtw": KNeighborsTimeSeriesClassifier(n_neighbors=1, distance="dtw"),
        "summary_rf": SummaryClassifier(
            estimator=RandomForestClassifier(n_estimators=200, random_state=settings.random_state),
            random_state=settings.random_state,
        ),
    }
