# Architecture

A deliberately small benchmark, set up so the numbers mean something.

## Flow

```mermaid
flowchart LR
    D[(ItalyPowerDemand<br/>bundled split)] --> TR[train split]
    D --> TE[test split]
    M[classifier registry] --> FIT[fit on train]
    TR --> FIT
    FIT --> PRED[predict test]
    TE --> PRED
    PRED --> SC[accuracy · macro-F1 · balanced acc]
    SC --> GATE[gate: best beats majority by a margin]
```

## The three models, on purpose

- **majority** — predicts the most frequent class. It exists to make every other number
  meaningful: "95% accuracy" is only impressive once you know the floor is ~50%.
- **knn_dtw** — 1-nearest-neighbour with Dynamic Time Warping. The classic time-series
  classification baseline that's famously hard to beat for univariate series with
  discriminative shape.
- **summary_rf** — extract summary statistics per series, then a random forest. The simple
  "just make it tabular" approach.

## Why the baseline is gated, not just shown

It's easy to report a single accuracy number and call a model good. The gate refuses to pass
unless the best model clears an absolute bar (≥ 0.85) **and** beats the majority baseline by
≥ 0.20 — so a model that merely memorised the class prior can't sneak through.

## The honest finding

On this dataset **KNN-DTW (0.95) beats the feature-summary random forest (0.73) by a wide
margin**. A good distance measure captures the shape information that hand-rolled summary
statistics throw away. The lesson — benchmark against a strong distance baseline before
reaching for feature engineering or heavier models — is exactly what the report states.

## Reproducibility

The dataset ships with sktime (its own fixed train/test split); the only stochastic model is
seeded. `make report` regenerates every number in the README and
[example report](reports/benchmark_report_example.md).
