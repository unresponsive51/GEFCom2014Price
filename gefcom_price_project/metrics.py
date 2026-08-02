from __future__ import annotations

import numpy as np
import pandas as pd


def mean_absolute_percentage_error(y_true: pd.Series, y_pred: pd.Series) -> float:
    denom = y_true.replace(0, np.nan).abs()
    return float(((y_true - y_pred).abs() / denom).dropna().mean())


def pinball_loss(y_true: pd.Series, y_pred: pd.Series, quantile: float) -> float:
    err = y_true - y_pred
    return float(np.maximum(quantile * err, (quantile - 1) * err).mean())


# 预测质量指标
def prediction_metrics(result: pd.DataFrame, pred_col: str = "q50") -> dict[str, float]:
    y_true = result["actual"]
    y_pred = result[pred_col]
    reference = result["reference_price"]
    actual_direction = np.sign(y_true / reference - 1.0)
    pred_direction = np.sign(y_pred / reference - 1.0)

    metrics = {
        "mae": float((y_true - y_pred).abs().mean()),
        "rmse": float(np.sqrt(((y_true - y_pred) ** 2).mean())),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
        "direction_accuracy": float((actual_direction == pred_direction).mean()),
    }
    for col in [c for c in result.columns if c.startswith("q")]:
        q = int(col[1:]) / 100
        metrics[f"pinball_{col}"] = pinball_loss(y_true, result[col], q)
    return metrics


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity - running_max
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 365 * 24) -> float:
    clean = returns.dropna()
    if clean.empty or clean.std() == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * clean.mean() / clean.std())


# 策略绩效指标
def strategy_metrics(result: pd.DataFrame) -> dict[str, float]:
    returns = result["strategy_return"].fillna(0)
    equity = 1.0 + returns.cumsum()
    trades = result[result["signal"] > 0]
    return {
        "total_return": float(returns.sum()),
        "total_spread_pnl": float(result.get("spread_pnl", pd.Series(dtype=float)).sum()),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(equity),
        "trade_count": float(len(trades)),
        "win_rate": float((trades["strategy_return"] > 0).mean()) if len(trades) else 0.0,
        "avg_trade_return": float(trades["strategy_return"].mean()) if len(trades) else 0.0,
        "avg_exposure": float(result["signal"].mean()),
    }
