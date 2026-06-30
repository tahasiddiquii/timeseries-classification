"""Configuration + the CI gate thresholds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    random_state: int = 0


# The best classifier must clear these to pass CI.
THRESHOLDS = {
    "best_accuracy_min": 0.85,
    "min_lift_over_majority": 0.20,  # best accuracy minus the majority baseline
}
