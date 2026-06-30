"""Benchmark + gate."""

from __future__ import annotations

import pytest

from ts_classification.benchmark import run_benchmark


@pytest.fixture(scope="module")
def report():
    return run_benchmark()


def test_gate_passes(report):
    assert report.passed(), f"gate failed on: {report.failures()}"


def test_knn_dtw_is_best(report):
    assert report.best().name == "knn_dtw"
    assert not report.best().is_baseline


def test_best_beats_majority_by_margin(report):
    assert report.best().accuracy > report.majority().accuracy
    assert report.aggregate["lift_over_majority"] >= 0.20


def test_honest_finding_distance_beats_summary(report):
    assert report.by_name("knn_dtw").accuracy > report.by_name("summary_rf").accuracy


def test_aggregate_keys(report):
    for key in ("best_model", "best_accuracy", "majority_accuracy", "lift_over_majority"):
        assert key in report.aggregate
