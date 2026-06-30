# timeseries-classification — benchmark report

ItalyPowerDemand (67 train / 1029 test univariate series, 2 classes). Each model is trained on the train split and scored on the held-out test split.

| model | accuracy | macro-F1 | balanced acc |
| --- | --- | --- | --- |
| knn_dtw 🏆 | 0.9504 | 0.9504 | 0.9505 |
| summary_rf | 0.7308 | 0.7306 | 0.7309 |
| majority (baseline) | 0.4985 | 0.3327 | 0.5000 |

**Best: `knn_dtw`** at 0.9504 accuracy — +0.452 over the majority baseline (0.4985).

**Gate: PASSED**

### Honest finding

The classic **KNN with Dynamic Time Warping beats the feature-summary random forest** by a wide margin on this dataset. For univariate series with discriminative shape, a good distance measure is hard to beat — reaching straight for tabular features leaves accuracy on the table. Always benchmark against a strong distance baseline.
