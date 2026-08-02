# GEFCom2014 Price Forecasting & Strategy Backtest

> [中文版 (Chinese)](README_CN.md)

A walk-forward backtesting framework for electricity price forecasting, built on the
[GEFCom2014](https://www.sciencedirect.com/journal/international-journal-of-forecasting/special-issue/9P7JB0ZSF0X)
price track data. The project predicts hourly zonal electricity prices and converts
forecasts into simple trading / procurement signals with full strategy evaluation.

## Project motivation

- Build an end-to-end **forecast → signal → backtest → metrics** loop.
- Practice strict **walk-forward validation** with no data leakage.
- Use quantile regression to produce probabilistic forecasts (q10 / q50 / q90).
- Evaluate both point-forecast accuracy and trading-strategy performance.

## Data

- **Source**: GEFCom2014 Price Track Task 15 (hourly locational marginal prices).
- **Target**: `Zonal Price` — the hourly electricity price in a given zone.
- **Exogenous inputs**: `Forecasted Total Load`, `Forecasted Zonal Load` (available
  for the target day — no leakage).
- **Time span**: 2011-01-01 through 2013-12-17 (hourly).
- **File**: `gefcom_dataset.csv` (placed at repo root for convenience).

## Project structure

```
.
├── gefcom_dataset.csv              # Hourly price & load data
├── run_gefcom_project.py           # CLI entry point
└── gefcom_price_project/           # Python package
    ├── config.py                   # Centralised configuration
    ├── data_loader.py              # Read, validate & clean the raw CSV
    ├── features.py                 # Day-ahead feature engineering (no leakage)
    ├── models.py                   # Quantile gradient boosting (scikit-learn)
    ├── forecast.py                 # Single-day forecast orchestrator
    ├── strategy.py                 # Forecast → trading signal rules
    ├── backtest.py                 # Walk-forward expanding-window backtest
    ├── metrics.py                  # Prediction & strategy evaluation
    └── run_experiment.py           # Argument parser & experiment runner
```

## Key design decisions

### Day-ahead, leakage-free features

The task is to forecast all 24 hours of a target date. Only information available
*before* that date may be used. All price-based features start at `lag_24` and
rolling statistics are computed on `price.shift(24)`, so no target-day actual price
ever leaks into the feature set.

### Quantile forecasts

Instead of a single point prediction, the model outputs three quantiles:

| Quantile | Interpretation |
|----------|---------------|
| **q10**  | Low price estimate (aggressive / bargain-hunting) |
| **q50**  | Median — used as the default point forecast |
| **q90**  | High price estimate (conservative / risk-management) |

Pinball loss evaluates probabilistic calibration; post-processing enforces
monotonicity (q10 ≤ q50 ≤ q90).

### Strategy

A simple threshold rule maps forecasts to hourly signals:

```
reference = yesterday's real price at the same hour
if predicted_price > reference × (1 + threshold):
    signal = 1   (buy / procure)
else:
    signal = 0   (sit out)
```

Transaction costs are applied as a fixed basis-point charge per trade.
Returns are additive (not compounded) because hourly power trades are
independent positions, not a rolling portfolio.

### Walk-forward backtest

The backtest uses an **expanding window**: for each target day *d*, the model
trains on all data before *d*, predicts the 24 hours of *d*, records the
forecasts and strategy P&L, then *d*'s real prices become available for the
next iteration. This mimics real-world deployment.

## Quick start

```bash
# Install dependencies
pip install pandas numpy scikit-learn

# Single-day forecast (Task 15 target date)
python run_gefcom_project.py --mode forecast --target-date 2013-12-17

# Walk-forward backtest over the last 30 days
python run_gefcom_project.py --mode backtest --backtest-days 30
```

### Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `backtest` | `forecast` (single day) or `backtest` (rolling) |
| `--target-date` | `2013-12-17` | Target date for single-day forecast |
| `--backtest-days` | `30` | Number of days in the backtest window |
| `--strategy-quantile` | `q50` | Which quantile to use for trading signals (`q10`/`q50`/`q90`) |
| `--threshold` | `0.01` | Min predicted price increase to trigger a trade |
| `--cost-bps` | `5.0` | Transaction cost in basis points |

## Evaluation metrics

**Prediction quality**: MAE, RMSE, MAPE, direction accuracy, pinball loss (per quantile).

**Strategy performance**: total return, Sharpe ratio (annualised), max drawdown,
win rate, trade count, average trade return, average signal exposure.

## References

- Hong, T., Pinson, P., & Fan, S. (2014). Global Energy Forecasting
  Competition 2014. *International Journal of Forecasting*, 30(2).
- GEFCom2014 data: [doi:10.1016/j.ijforecast.2013.07.005](https://doi.org/10.1016/j.ijforecast.2013.07.005)

## License

This project is for educational and research purposes.
