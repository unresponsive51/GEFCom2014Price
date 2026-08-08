# GEFCom2014 Electricity Procurement & Price Forecasting

> [中文版 (Chinese)](README_CN.md)

A walk-forward backtesting system for day-ahead electricity price forecasting and
procurement decision support, built on the
[GEFCom2014](https://www.sciencedirect.com/journal/international-journal-of-forecasting/special-issue/9P7JB0ZSF0X)
price track data.

## Overview

You operate a regional power grid. Every day you must decide, for each of the
next 24 hours: **pre-buy electricity today at a known reference price, or wait
and buy tomorrow at the uncertain spot price?**

This project uses quantile regression to predict tomorrow's hourly price
distribution, then applies a threshold-based procurement rule to each hour, and
evaluates the resulting savings through walk-forward backtesting.

```text
Raw data (5 columns)
  → 20-dimensional features (strict day-ahead, zero leakage)
    → 5 quantile forecasts (q10 / q25 / q50 / q75 / q90)
      → Procurement decision per hour (pre-buy or spot-buy)
        → Savings = baseline_cost − actual_cost
          → Walk-forward backtest + 30 strategy grid comparison
            → Purchaser Sharpe ratio + max drawdown analysis
```

## Key results (30-day walk-forward backtest)

| Strategy | Total Savings | Savings Rate | Pre-buy Ratio | Accuracy | Purchaser Sharpe | Max Drawdown |
|----------|-------------:|:------------:|:-------------:|:--------:|:----------------:|:------------:|
| **q75 + 5%** | **$27.9M** | **10.95%** | 52.9% | 75.3% | 11.4 | −0.18% |
| **q50 + 1%** | $20.1M | 7.88% | 40.1% | 82.0% | **12.7** | **−0.10%** |

- **Direction accuracy**: 73.6% (well above random 50%)
- **MAE**: $9.07/MWh | **MAPE**: 12.25%
- **Pre-buy accuracy**: 82% (q50+1%) — only pre-buy when the model is confident
- The best strategy saves ~11% of total procurement cost over 30 days

> **q75+5% for maximum absolute savings; q50+1% for the smoothest, lowest-drawdown experience.**

## Project structure

```
.
├── gefcom_dataset.csv              # Hourly price & load data (2011–2013)
├── run_gefcom_project.py           # CLI entry point
├── plot_backtest.py                # Backtest chart generation
├── EXPLANATION.md                  # Detailed project walkthrough (Chinese)
├── RUN_REPORT_v2.md                # v2 run report with full results
└── gefcom_price_project/           # Core Python package
    ├── config.py                   # Centralised configuration (frozen dataclass)
    ├── data_loader.py              # CSV → validate → parse timestamps → clean
    ├── features.py                 # Day-ahead features (20 dims, shift(24) anti-leakage)
    ├── models.py                   # Quantile gradient boosting × 5
    ├── forecast.py                 # Single-day forecast orchestrator
    ├── strategy.py                 # Purchaser-side threshold rule + cost accounting
    ├── backtest.py                 # Walk-forward expanding-window engine
    ├── metrics.py                  # Prediction + strategy + purchaser metrics
    └── run_experiment.py           # CLI: forecast / backtest / compare modes
```

## Design highlights

### Zero-leakage feature engineering

The cardinal rule: when forecasting day *D*, **no actual price from day *D* may
enter any feature**. All price-derived features start at `lag_24` and rolling
statistics are computed on `price.shift(24)`. Load forecasts for day *D* are
fair game (they are published before the day begins).

### Quantile forecasts (5 quantiles)

Instead of a single point prediction, the model outputs five quantiles:

| Quantile | Interpretation |
|----------|---------------|
| q10, q25 | Low estimates — aggressive / bargain-hunting |
| **q50**   | **Median — default point forecast** |
| q75, q90 | High estimates — conservative / risk-management |

Post-processing enforces monotonicity (q10 ≤ q25 ≤ q50 ≤ q75 ≤ q90).

### Purchaser-side strategy

You *must* buy `forecast_zonal_load` (MWh) every hour. The only choice is timing:

```
reference = yesterday's actual price at the same hour

if predicted_price > reference × (1 + threshold):
    signal = 1   → pre-buy today at reference price (lock in)
else:
    signal = 0   → buy tomorrow at spot price (actual)

savings = signal × load × (actual − reference)
```

- **signal=1 & actual > reference** → positive savings (bought cheap)
- **signal=1 & actual < reference** → negative savings (overpaid)
- **signal=0** → zero savings (same as baseline — all spot-buy)

### `compare` mode — efficient grid search

Trains 5 quantile models **once**, then post-processes 30 strategy combinations
(5 quantiles × 6 thresholds: 0% / 0.5% / 1% / 2% / 3% / 5%) without re-training.
Instant comparison across the full parameter grid.

### Walk-forward backtest

Expanding window: for each target day *d*, train on all data before *d*,
predict the 24 hours of *d*, record savings, then advance the window.

| Parameter | Value |
|-----------|------|
| Min training days | 365 |
| Default backtest window | 30 days |
| Data granularity | Hourly (720 predictions per 30-day run) |

## Quick start

```bash
# Install dependencies
pip install pandas numpy scikit-learn

# Single-day forecast (Task 15 target date)
python run_gefcom_project.py --mode forecast --target-date 2013-12-17

# 30-day walk-forward backtest
python run_gefcom_project.py --mode backtest --backtest-days 30

# Full strategy grid comparison (5 quantiles × 6 thresholds = 30 combos)
python run_gefcom_project.py --mode compare --backtest-days 30
```

### Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `backtest` | `forecast` (single day) / `backtest` (rolling) / `compare` (grid search) |
| `--target-date` | `2013-12-17` | Target date for single-day forecast |
| `--backtest-days` | `30` | Number of days in the backtest window |
| `--strategy-quantile` | `q50` | Which quantile drives the trading signal (`q10`/`q25`/`q50`/`q75`/`q90`) |
| `--threshold` | `0.01` | Min predicted increase over reference to trigger pre-buy |
| `--min-train-days` | `365` | Minimum training data required before first forecast |

## Evaluation metrics

**Prediction quality**: MAE, RMSE, MAPE, direction accuracy, pinball loss (per quantile).

**Purchaser strategy**: total savings, savings rate, pre-buy accuracy,
pre-buy price MAE/MAPE, best/worst single-hour P&L, purchaser Sharpe ratio
(annualised daily savings rate), max drawdown (depth, peak/trough/recovery dates).

## References

- Hong, T., Pinson, P., & Fan, S. (2014). Global Energy Forecasting
  Competition 2014. *International Journal of Forecasting*, 30(2).
- GEFCom2014 data: [doi:10.1016/j.ijforecast.2013.07.005](https://doi.org/10.1016/j.ijforecast.2013.07.005)

## License

This project is for educational and research purposes.
