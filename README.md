# Customer churn prediction

**New demonstration implementation · synthetic data.** Created for this repository. All figures come from the included example run. They describe no prior personal or organizational work.

## Study design

How many future cancellations appear in the highest-risk fraction of accounts?

Generate 5,000 independent subscription snapshots using seed 42. Tenure, support tickets, inactivity and monthly billing determine the probability of a simulated next-month cancellation through a logistic link. Fit scaled logistic regression on 70% and rank the untouched 30% by score. Ties follow input order.

Lift divides precision in the selected group by overall holdout prevalence. At a 10% budget, 90 of 150 selected accounts have simulated events. Doubling the budget captures 145 but lowers lift. The generator and model share a functional form, which favors this baseline.

Scenario net equals events × 0.20 assumed save rate × 80 margin units minus 3 per contact. These are illustrative assumptions. No intervention was randomized, so this cannot measure incremental retention or realized revenue. Edit generate() and campaign() in study/study.py to test different assumptions.

## Reproduce locally

Use Python 3.13 from the repository root. The following commands target macOS and Linux. On Windows activate with `.venv\Scripts\activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m study
python -m unittest discover -s tests -v
```

The analysis runs offline after installation. GitHub Actions repeats the run and compares report files within the same environment. Floating-point details can vary across platforms.

## Recorded run

| budget | lift | events | recall | scenario_net |
|---|---|---|---|---|
| 5% | 3.598616 | 52 | 0.179931 | 607.0 |
| 10% | 3.114187 | 90 | 0.311419 | 990.0 |
| 20% | 2.508651 | 145 | 0.50173 | 1420.0 |
| 50% | 1.695502 | 245 | 0.847751 | 1670.0 |
| 100% | 1.0 | 289 | 1.0 | 124.0 |



![Synthetic churn | Lift by contact budget](reports/comparison.svg)

[Full CSV](reports/summary.csv) · [JSON](reports/metrics.json) · [Analysis notebook](notebooks/analysis.ipynb) · [Implementation](study/study.py)

The notebook uses the same environment in an optional Jupyter frontend. Run all cells in order. The CLI regenerates all three report files. README values are a snapshot.
