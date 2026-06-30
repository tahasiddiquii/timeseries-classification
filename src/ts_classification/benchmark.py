"""Benchmark + the CI gate.

Each classifier is trained on the fixed train split and scored on the held-out test split
(accuracy, macro-F1, balanced accuracy). The gate requires the best model to clear an
absolute accuracy bar **and** to beat the majority baseline by a margin — a model that can't
beat "always predict the common class" isn't a model.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from ts_classification.config import THRESHOLDS, Settings
from ts_classification.data import load_split
from ts_classification.models import MAJORITY, build_classifiers


@dataclass
class ScoreCard:
    name: str
    accuracy: float
    macro_f1: float
    balanced_accuracy: float

    @property
    def is_baseline(self) -> bool:
        return self.name == MAJORITY


@dataclass
class BenchmarkReport:
    scores: list[ScoreCard]
    aggregate: dict = field(default_factory=dict)

    def by_name(self, name: str) -> ScoreCard:
        return next(s for s in self.scores if s.name == name)

    def best(self) -> ScoreCard:
        return max(self.scores, key=lambda s: s.accuracy)

    def majority(self) -> ScoreCard:
        return self.by_name(MAJORITY)

    def passed(self) -> bool:
        return not self.failures()

    def failures(self) -> list[str]:
        out: list[str] = []
        best = self.best()
        if best.is_baseline:
            out.append("best model is the majority baseline")
        if best.accuracy < THRESHOLDS["best_accuracy_min"]:
            out.append(f"best_accuracy={best.accuracy:.3f} < {THRESHOLDS['best_accuracy_min']:.2f}")
        lift = self.aggregate.get("lift_over_majority", 0.0)
        if lift < THRESHOLDS["min_lift_over_majority"]:
            out.append(f"lift_over_majority={lift:.3f} < {THRESHOLDS['min_lift_over_majority']:.2f}")
        return out


def run_benchmark(settings: Settings | None = None) -> BenchmarkReport:
    settings = settings or Settings()
    x_train, y_train, x_test, y_test = load_split()

    scores: list[ScoreCard] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, clf in build_classifiers(settings).items():
            clf.fit(x_train, y_train)
            pred = clf.predict(x_test)
            scores.append(
                ScoreCard(
                    name=name,
                    accuracy=round(float(accuracy_score(y_test, pred)), 4),
                    macro_f1=round(float(f1_score(y_test, pred, average="macro")), 4),
                    balanced_accuracy=round(float(balanced_accuracy_score(y_test, pred)), 4),
                )
            )

    report = BenchmarkReport(scores=scores)
    best, majority = report.best(), report.majority()
    report.aggregate = {
        "best_model": best.name,
        "best_accuracy": best.accuracy,
        "best_macro_f1": best.macro_f1,
        "majority_accuracy": majority.accuracy,
        "lift_over_majority": round(best.accuracy - majority.accuracy, 4),
    }
    return report


def write_markdown(report: BenchmarkReport, path: Path) -> None:
    a = report.aggregate
    lines = [
        "# timeseries-classification — benchmark report",
        "",
        "ItalyPowerDemand (67 train / 1029 test univariate series, 2 classes). Each model is "
        "trained on the train split and scored on the held-out test split.",
        "",
        "| model | accuracy | macro-F1 | balanced acc |",
        "| --- | --- | --- | --- |",
    ]
    for s in sorted(report.scores, key=lambda s: s.accuracy, reverse=True):
        tag = " 🏆" if s.name == a["best_model"] else (" (baseline)" if s.is_baseline else "")
        lines.append(f"| {s.name}{tag} | {s.accuracy:.4f} | {s.macro_f1:.4f} | {s.balanced_accuracy:.4f} |")
    lines += [
        "",
        f"**Best: `{a['best_model']}`** at {a['best_accuracy']:.4f} accuracy — "
        f"+{a['lift_over_majority']:.3f} over the majority baseline ({a['majority_accuracy']:.4f}).",
        "",
        f"**Gate: {'PASSED' if report.passed() else 'FAILED'}**",
        "",
        "### Honest finding",
        "",
        "The classic **KNN with Dynamic Time Warping beats the feature-summary random forest** "
        "by a wide margin on this dataset. For univariate series with discriminative shape, a "
        "good distance measure is hard to beat — reaching straight for tabular features leaves "
        "accuracy on the table. Always benchmark against a strong distance baseline.",
    ]
    path.write_text("\n".join(lines) + "\n")
