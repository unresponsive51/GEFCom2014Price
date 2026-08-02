from __future__ import annotations

import pandas as pd


def apply_threshold_strategy(
    forecast: pd.DataFrame,
    pred_col: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    out = forecast.copy()
    out["signal"] = (out[pred_col] > out["reference_price"] * (1.0 + threshold)).astype(int)
    out["actual_return"] = out["actual"] / out["reference_price"] - 1.0
    out["cost"] = out["signal"] * cost_bps / 10_000.0
    out["strategy_return"] = out["signal"] * out["actual_return"] - out["cost"]
    out["baseline_return"] = out["actual_return"]
    out["spread_pnl"] = out["signal"] * (out["actual"] - out["reference_price"])
    out["cumulative_return"] = out["strategy_return"].fillna(0).cumsum()
    out["equity"] = 1.0 + out["cumulative_return"]
    return out
