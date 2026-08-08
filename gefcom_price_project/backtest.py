from __future__ import annotations

import pandas as pd

from .features import modeling_frame
from .forecast import forecast_target_day_from_frame
from .strategy import apply_threshold_strategy


def walk_forward_backtest(
    raw_df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
    backtest_days: int = 30,
    min_train_days: int = 365,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    strategy_quantile: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
    random_state: int = 42,
    apply_strategy: bool = True,
) -> pd.DataFrame:
    frame = modeling_frame(raw_df)
    dates = pd.Series(sorted(raw_df["timestamp"].dt.normalize().unique()))
    first_allowed = raw_df["timestamp"].min().normalize() + pd.Timedelta(days=min_train_days)
    dates = dates[dates >= first_allowed]

    if start_date:
        dates = dates[dates >= pd.Timestamp(start_date).normalize()]
    if end_date:
        dates = dates[dates <= pd.Timestamp(end_date).normalize()]
    if backtest_days:
        dates = dates.tail(backtest_days)

    outputs = []
    for day in dates:
        forecast, _ = forecast_target_day_from_frame(
            frame,
            target_date=str(day.date()),
            quantiles=quantiles,
            strategy_quantile=strategy_quantile,
            threshold=threshold,
            cost_bps=cost_bps,
            random_state=random_state,
            apply_strategy=apply_strategy,
        )
        outputs.append(forecast)

    if not outputs:
        raise ValueError("No backtest dates selected")
    result = pd.concat(outputs, ignore_index=True)

    if apply_strategy:
        result["cumulative_return"] = result["strategy_return"].fillna(0).cumsum()
        result["equity"] = 1.0 + result["cumulative_return"]
    return result


def postprocess_strategy(
    raw_result: pd.DataFrame,
    strategy_quantile: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Apply strategy & cumulative metrics to a raw (strategy‑free) result."""
    out = apply_threshold_strategy(
        raw_result,
        pred_col=strategy_quantile,
        threshold=threshold,
        cost_bps=cost_bps,
    )
    out["cumulative_return"] = out["strategy_return"].fillna(0).cumsum()
    out["equity"] = 1.0 + out["cumulative_return"]
    return out
