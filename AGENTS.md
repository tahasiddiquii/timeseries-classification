# Agent / contributor guide

Orientation for an AI agent or new contributor working in this repo.

## What this is

An honest **time-series classification** benchmark: a majority baseline, KNN with Dynamic
Time Warping, and a feature-summary random forest, scored on a held-out test split with a
gate that the best model must beat the baseline. Uses a bundled sktime dataset, so it runs
**fully offline**.

## Layout

```
src/ts_classification/
  data.py        load the bundled ItalyPowerDemand train/test split
  models.py      classifier registry (majority · knn_dtw · summary_rf)
  benchmark.py   train + score + gate (THRESHOLDS); markdown report
  cli.py         benchmark / demo
tests/           one file per module
reports/         benchmark_report_example.md (committed proof)
```

## Conventions

- Python 3.11+ (CI pins 3.12). `from __future__ import annotations` everywhere. Ruff for
  lint/format (`make fmt`, `make lint`); line length 110.
- **Always include the majority baseline.** A classifier that can't beat "predict the common
  class" is not a result; the gate enforces a real margin over it.
- **Fixed train/test split, seeded models.** The bundled dataset ships its own split; the
  only stochastic model is seeded — so the benchmark is reproducible.
- **Never hand-write metrics.** Every number comes from `run_benchmark()`. Change something,
  regenerate (`make report`), update the README.

## Definition of done

```bash
make lint        # ruff clean
make test        # all tests pass
make benchmark   # gate exits 0 (best accuracy >= 0.85 and >= +0.20 over majority)
```

The same checks run in CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Extending

- New classifier: add it to `build_classifiers()` (sktime classifiers work directly), add a test.
- New dataset: point `load_split()` at another bundled sktime dataset; the rest is generic.
- New metric: compute it in `run_benchmark` and surface it in the report.
