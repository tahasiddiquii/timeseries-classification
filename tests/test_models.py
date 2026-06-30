"""Classifier registry."""

from __future__ import annotations

from ts_classification.models import MAJORITY, build_classifiers


def test_registry_has_baseline_and_models():
    models = build_classifiers()
    assert {"majority", "knn_dtw", "summary_rf"} <= set(models)
    assert MAJORITY in models
