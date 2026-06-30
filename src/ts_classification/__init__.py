"""timeseries-classification — honest TSC benchmarking.

A majority baseline, a classic distance-based classifier (KNN-DTW), and a feature-summary
model are evaluated on a bundled time-series dataset, with a gate requiring the best model
to clearly beat the baseline. Runs fully offline and reproducibly.
"""

from __future__ import annotations

from ts_classification.benchmark import (
    THRESHOLDS,
    BenchmarkReport,
    ScoreCard,
    run_benchmark,
)
from ts_classification.config import Settings
from ts_classification.data import load_split
from ts_classification.models import build_classifiers

__version__ = "0.1.0"

__all__ = [
    "THRESHOLDS",
    "BenchmarkReport",
    "ScoreCard",
    "Settings",
    "build_classifiers",
    "load_split",
    "run_benchmark",
    "__version__",
]
