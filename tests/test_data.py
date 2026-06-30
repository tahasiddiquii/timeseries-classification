"""Dataset split."""

from __future__ import annotations

from ts_classification.data import load_split


def test_split_shapes_and_classes():
    x_train, y_train, x_test, y_test = load_split()
    assert len(x_train) == 67
    assert len(x_test) == 1029
    assert {str(c) for c in y_train} == {"1", "2"}
