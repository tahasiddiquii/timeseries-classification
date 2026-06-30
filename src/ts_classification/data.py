"""Dataset loading.

The bundled ItalyPowerDemand series (electricity demand, classified as October-March vs
April-September). It ships with sktime — 67 train / 1029 test univariate series — so the
benchmark runs offline with a fixed train/test split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sktime.datasets import load_italy_power_demand


def load_split() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    x_train, y_train = load_italy_power_demand(split="train", return_type="nested_univ")
    x_test, y_test = load_italy_power_demand(split="test", return_type="nested_univ")
    return x_train, y_train, x_test, y_test
