from __future__ import annotations

import argparse
from pathlib import Path

from .backtest import walk_forward_backtest
from .config import DEFAULT_DATA_PATH, ExperimentConfig
from .data_loader import load_dataset
from .forecast import forecast_target_day
from .metrics import prediction_metrics, strategy_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GEFCom2014 price forecasting and strategy backtest v1")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--target-date", default="2013-12-17")
    parser.add_argument("--mode", choices=["forecast", "backtest"], default="backtest")
    parser.add_argument("--backtest-days", type=int, default=30)
    parser.add_argument("--min-train-days", type=int, default=365)
    parser.add_argument("--strategy-quantile", choices=["q10", "q50", "q90"], default="q50")
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    return parser.parse_args()


def print_metrics(title: str, metrics: dict[str, float]) -> None:
    print(f"\n{title}")
    for key, value in metrics.items():
        if key in {"mape", "direction_accuracy", "total_return", "win_rate", "avg_trade_return", "avg_exposure"}:
            print(f"{key:>22}: {value: .2%}")
        else:
            print(f"{key:>22}: {value: .4f}")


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

    if args.mode == "forecast":
        result, meta = forecast_target_day(
            raw,
            target_date=cfg.target_date,
            quantiles=cfg.quantiles,
            strategy_quantile=cfg.strategy_quantile,
            threshold=cfg.threshold,
            cost_bps=cfg.cost_bps,
            random_state=cfg.random_state,
        )
        print("\nForecast metadata")
        for key, value in meta.items():
            if key != "feature_columns":
                print(f"{key:>22}: {value}")
        print_metrics("Prediction metrics", prediction_metrics(result, cfg.strategy_quantile))
        print_metrics("Strategy metrics", strategy_metrics(result))
        print("\nForecast rows")
        print(result[["timestamp", "actual", "reference_price", "q10", "q50", "q90", "signal", "strategy_return"]].to_string(index=False))
    else:
        result = walk_forward_backtest(
            raw,
            backtest_days=cfg.backtest_days,
            min_train_days=cfg.min_train_days,
            quantiles=cfg.quantiles,
            strategy_quantile=cfg.strategy_quantile,
            threshold=cfg.threshold,
            cost_bps=cfg.cost_bps,
            random_state=cfg.random_state,
        )
        print(f"\nWalk-forward backtest rows: {len(result)}")
        print(f"Backtest range: {result['timestamp'].min()} -> {result['timestamp'].max()}")
        print_metrics("Prediction metrics", prediction_metrics(result, cfg.strategy_quantile))
        print_metrics("Strategy metrics", strategy_metrics(result))
        print("\nLast 10 rows")
        print(result[["timestamp", "actual", "reference_price", "q50", "signal", "strategy_return", "equity"]].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
