# timeseries-classification

> **Time-series classification, benchmarked honestly.** A majority baseline, classic
> **KNN-DTW**, and a feature-summary model on a bundled dataset — scored on a held-out test
> split with a gate that the best model must **beat the baseline by a real margin**. Includes
> the honest finding that the simple distance method wins. **Fully offline.**

[![CI](https://github.com/tahasiddiquii/timeseries-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/timeseries-classification/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![sktime](https://img.shields.io/badge/sktime-1.x-orange)
![license](https://img.shields.io/badge/license-MIT-green)

The most common mistake in ML benchmarking is reporting one accuracy number with no floor to
compare it against. This repo always carries a majority baseline and gates a real margin over
it — the same rigor as my [forecasting](https://github.com/tahasiddiquii/timeseries-forecasting)
and [tabular-ml](https://github.com/tahasiddiquii/tabular-ml) repos, applied to TSC.

## Results

`ts-classify benchmark` ([report](reports/benchmark_report_example.md)) — ItalyPowerDemand,
67 train / 1029 test univariate series, 2 classes:

| model | accuracy | macro-F1 | balanced acc |
| --- | --- | --- | --- |
| **knn_dtw** 🏆 | **0.9504** | 0.9504 | 0.9505 |
| summary_rf | 0.7308 | 0.7306 | 0.7309 |
| majority *(baseline)* | 0.4985 | 0.3327 | 0.5000 |

**KNN-DTW reaches 0.95 accuracy — +0.45 over the majority baseline.** The gate requires the
best model to clear 0.85 *and* beat majority by ≥ 0.20.

### The honest finding

**The classic distance method beats the feature-summary random forest by 22 points** (0.95 vs
0.73). For univariate series with discriminative shape, Dynamic Time Warping captures
information that hand-rolled summary statistics discard. Always benchmark against a strong
distance baseline before reaching for feature engineering — the report says so.

## What this demonstrates

| Practice | Where |
| --- | --- |
| A baseline you must beat (gated, not just shown) | [benchmark.py](src/ts_classification/benchmark.py) |
| Classic TSC: KNN + Dynamic Time Warping | [models.py](src/ts_classification/models.py) |
| Feature-based TSC (summary stats → random forest) | [models.py](src/ts_classification/models.py) |
| Held-out evaluation: accuracy · macro-F1 · balanced accuracy | [benchmark.py](src/ts_classification/benchmark.py) |

## Quickstart

```bash
make dev                  # venv + install -e ".[dev]"  (sktime, scikit-learn)

ts-classify benchmark     # train + score all classifiers + the gate
```

No keys, no downloads — the dataset ships with sktime.

## Why you can trust the numbers

- **A floor for every number.** The majority baseline makes "95%" meaningful — and the gate
  enforces a real margin over it, so a model that just learned the class prior can't pass.
- **Fixed split, seeded models.** The bundled dataset ships its own train/test split; the only
  stochastic model is seeded. `make report` regenerates every number.
- **Honest comparison.** Three models, ranked transparently — including the result that the
  simpler distance method wins.

## Layout

```
src/ts_classification/  data · models · benchmark · cli
reports/  benchmark_report_example.md
```

## Related repositories

Part of a portfolio on production ML & LLM engineering:

- [ai-harness](https://github.com/tahasiddiquii/ai-harness) · [llm-eval-observability](https://github.com/tahasiddiquii/llm-eval-observability) · [llm-guardrails-redteam](https://github.com/tahasiddiquii/llm-guardrails-redteam) · [hybrid-graph-rag](https://github.com/tahasiddiquii/hybrid-graph-rag)
- [support-copilot](https://github.com/tahasiddiquii/support-copilot) · [invoice-ap-agent](https://github.com/tahasiddiquii/invoice-ap-agent) · [deep-research-agent](https://github.com/tahasiddiquii/deep-research-agent) · [vendor-risk-agent](https://github.com/tahasiddiquii/vendor-risk-agent)
- [timeseries-forecasting](https://github.com/tahasiddiquii/timeseries-forecasting) · [tabular-ml](https://github.com/tahasiddiquii/tabular-ml)
- **timeseries-classification** — this repo.

## License

MIT © 2026 Taha Siddiqui
