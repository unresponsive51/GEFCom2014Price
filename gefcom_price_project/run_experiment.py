from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from .backtest import postprocess_strategy, walk_forward_backtest
from .config import DEFAULT_DATA_PATH, ExperimentConfig
from .data_loader import load_dataset
from .forecast import forecast_target_day
from .metrics import (
    prediction_metrics,
    purchaser_dd_report,
    purchaser_metrics,
    strategy_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEFCom2014 price forecasting & power‑purchaser backtest"
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--target-date", default="2013-12-17")
    parser.add_argument(
        "--mode",
        choices=["forecast", "backtest", "compare"],
        default="backtest",
        help="compare = run backtest once then evaluate many (quantile × threshold) combos",
    )
    parser.add_argument("--backtest-days", type=int, default=30)
    parser.add_argument("--min-train-days", type=int, default=365)
    parser.add_argument(
        "--strategy-quantile",
        choices=["q10", "q25", "q50", "q75", "q90"],
        default="q50",
    )
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    return parser.parse_args()


# ── Pretty printing ────────────────────────────────────────────────────

def print_metrics(title: str, metrics: dict[str, float]) -> None:
    pct_keys = {
        "mape", "direction_accuracy", "total_return", "win_rate",
        "avg_trade_return", "avg_exposure", "savings_rate", "correct_rate",
        "prebuy_price_mape", "prebuy_ratio",
    }
    print(f"\n{title}")
    for key, value in metrics.items():
        if key in pct_keys:
            print(f"  {key:>24}: {value: .2%}")
        elif abs(value) >= 100:
            print(f"  {key:>24}: {value:,.2f}")
        elif abs(value) >= 1:
            print(f"  {key:>24}: {value: .4f}")
        else:
            print(f"  {key:>24}: {value: .6f}")


def print_comparison_table(rows: list[dict[str, float]]) -> None:
    """Print a compact comparison table."""
    print("\n" + "=" * 95)
    print("Strategy comparison  —  (quantile, threshold)  →  total savings")
    print("=" * 95)
    header = (
        f"{'Quantile':>9}  {'Thr':>5}  "
        f"{'Savings $':>12}  {'Rate':>7}  "
        f"{'Prebuy%':>7}  {'Correct%':>8}  "
        f"{'PrMAE $':>7}  {'PrMAPE':>7}  {'SvMAE$':>8}  {'Hrs':>5}"
    )
    print(header)
    print("-" * 95)

    # Sort by savings descending
    sorted_rows = sorted(rows, key=lambda r: r["total_savings"], reverse=True)
    for r in sorted_rows:
        print(
            f"{r['strategy_quantile']:>7.2f}  "
            f"{r['threshold']:>5.1%}  "
            f"{r['total_savings']:>12,.0f}  "
            f"{r['savings_rate']:>6.2%}  "
            f"{r['prebuy_ratio']:>6.1%}  "
            f"{r['correct_rate']:>7.1%}  "
            f"{r['prebuy_price_mae']:>7.2f}  "
            f"{r['prebuy_price_mape']:>6.2%}  "
            f"{r['prebuy_savings_mae']:>8,.0f}  "
            f"{r['prebuy_hours']:>5.0f}"
        )
    print("-" * 95)

    best = sorted_rows[0]
    print(
        f"Best: q={best['strategy_quantile']:.2f}  "
        f"thr={best['threshold']:.1%}  "
        f"savings=${best['total_savings']:,.0f}  "
        f"rate={best['savings_rate']:.2%}"
    )


# ── Main ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        data_path=args.data_path,
        target_date=args.target_date,
        strategy_quantile=args.strategy_quantile,
        threshold=args.threshold,
        cost_bps=args.cost_bps,
        min_train_days=args.min_train_days,
        backtest_days=args.backtest_days,
    )
    raw = load_dataset(cfg.data_path)

    # ── forecast mode ─────────────────────────────────────────────────
    if args.mode == "forecast":
        result, meta = forecast_target_day(
            raw,
            target_date=cfg.target_date,
            quantiles=cfg.quantiles,
            strategy_quantile=cfg.strategy_quantile,
            threshold=cfg.threshold,
            cost_bps=cfg.cost_bps,
            random_state=cfg.random_state,
            apply_strategy=True,
        )
        print("\nForecast metadata")
        for key, value in meta.items():
            if key != "feature_columns":
                print(f"{key:>22}: {value}")

        print_metrics("Prediction metrics", prediction_metrics(result, cfg.strategy_quantile))
        print_metrics("Strategy metrics (trader view)", strategy_metrics(result))
        print_metrics(
            "Purchaser metrics (buyer view)",
            purchaser_metrics(result, cfg.strategy_quantile, cfg.threshold),
        )
        print(f"\nDrawdown report:\n{purchaser_dd_report(result)}\n")
        print("\nForecast rows")
        cols = [
            "timestamp", "actual", "reference_price", "forecast_zonal_load",
            "q10", "q50", "q90", "signal", "savings", "total_cost",
        ]
        print(result[cols].to_string(index=False))

    # ── backtest mode ─────────────────────────────────────────────────
    elif args.mode == "backtest":
        result = walk_forward_backtest(
            raw,
            backtest_days=cfg.backtest_days,
            min_train_days=cfg.min_train_days,
            quantiles=cfg.quantiles,
            strategy_quantile=cfg.strategy_quantile,
            threshold=cfg.threshold,
            cost_bps=cfg.cost_bps,
            random_state=cfg.random_state,
            apply_strategy=True,
        )
        print(f"\nWalk-forward backtest rows: {len(result)}")
        print(f"Backtest range: {result['timestamp'].min()} -> {result['timestamp'].max()}")
        print_metrics("Prediction metrics", prediction_metrics(result, cfg.strategy_quantile))
        print_metrics("Strategy metrics (trader view)", strategy_metrics(result))
        print_metrics(
            "Purchaser metrics (buyer view)",
            purchaser_metrics(result, cfg.strategy_quantile, cfg.threshold),
        )
        print(f"\nDrawdown report:\n{purchaser_dd_report(result)}\n")
        print("\nLast 10 rows")
        cols = [
            "timestamp", "actual", "reference_price", "forecast_zonal_load",
            "q50", "signal", "savings", "total_cost",
        ]
        print(result[cols].tail(10).to_string(index=False))

    # ── compare mode ──────────────────────────────────────────────────
    else:  # compare
        # Quantile set for prediction (must cover all strategy quantiles)
        pred_quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)

        # Run backtest ONCE without strategy
        print("\nRunning backtest (raw predictions, no strategy) ...")
        raw_result = walk_forward_backtest(
            raw,
            backtest_days=cfg.backtest_days,
            min_train_days=cfg.min_train_days,
            quantiles=pred_quantiles,
            random_state=cfg.random_state,
            apply_strategy=False,
        )
        print(f"Backtest rows: {len(raw_result)}")
        print(f"Range: {raw_result['timestamp'].min()} -> {raw_result['timestamp'].max()}")

        # Base prediction metrics (independent of strategy)
        print_metrics("Base prediction metrics", prediction_metrics(raw_result, "q50"))

        # Grid: strategy_quantile × threshold
        strategy_quantiles = ["q10", "q25", "q50", "q75", "q90"]
        thresholds = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]

        rows: list[dict[str, float]] = []
        for sq, th in itertools.product(strategy_quantiles, thresholds):
            r = postprocess_strategy(
                raw_result.copy(),
                strategy_quantile=sq,
                threshold=th,
                cost_bps=cfg.cost_bps,
            )
            m = purchaser_metrics(r, pred_col=sq, threshold=th)
            rows.append(m)

        print_comparison_table(rows)


if __name__ == "__main__":
    main()
