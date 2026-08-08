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


# ── Purchaser risk / return metrics ───────────────────────────────────

def purchaser_sharpe(result: pd.DataFrame) -> float:
    """Purchaser Sharpe ratio: stability of daily savings rates.

    Groups savings by calendar day, computes each day's savings rate
    (savings ÷ baseline_cost), then returns the annualised Sharpe of
    those daily rates.  A high value means the strategy saves money
    *consistently* — few or no days where pre‑buying lost money.

    Annualisation uses √365 (daily → yearly).
    """
    if "date" not in result.columns:
        return 0.0
    daily = result.groupby("date", sort=False).agg(
        daily_savings=("savings", "sum"),
        daily_baseline=("baseline_cost", "sum"),
    )
    daily["rate"] = daily["daily_savings"] / daily["daily_baseline"].replace(0, np.nan)
    rates = daily["rate"].dropna()
    if rates.empty or rates.std(ddof=1) == 0:
        return 0.0
    return float(rates.mean() / rates.std(ddof=1) * np.sqrt(365))


def purchaser_max_drawdown(result: pd.DataFrame) -> dict[str, float]:
    """Maximum drawdown on the cumulative‑savings curve (purchaser view).

    Returns
    -------
    dict with keys:
        max_drawdown     — deepest trough below peak ($, negative)
        max_dd_pct       — drawdown ÷ total baseline cost
        dd_peak_time     — timestamp when the peak was reached
        dd_trough_time   — timestamp of the trough
        dd_recovery_time — when cum‑savings first regained the peak
                           (or empty string if not recovered)
    """
    cum = result["savings"].cumsum()
    running_max = cum.cummax()
    drawdown = cum - running_max

    trough_idx = drawdown.idxmin()
    max_dd = float(drawdown[trough_idx])

    peak_idx = cum.loc[:trough_idx].idxmax()

    # Recovery: first timestamp ≥ trough where cum ≥ running_max[peak]
    beyond = cum.loc[trough_idx:]
    recovered = beyond[beyond >= running_max.loc[peak_idx]]
    recovery_idx = recovered.index[0] if len(recovered) else None

    total_baseline = float(result["baseline_cost"].sum())
    max_dd_pct = max_dd / total_baseline if total_baseline else 0.0

    return {
        "max_drawdown": max_dd,
        "max_dd_pct": max_dd_pct,
        "dd_peak_time": str(result.loc[peak_idx, "timestamp"]),
        "dd_trough_time": str(result.loc[trough_idx, "timestamp"]),
        "dd_recovery_time": str(result.loc[recovery_idx, "timestamp"]) if recovery_idx else "",
    }


# ── Purchaser metrics ─────────────────────────────────────────────────
def purchaser_metrics(
    result: pd.DataFrame,
    pred_col: str = "q50",
    threshold: float = 0.01,
) -> dict[str, float]:
    """Evaluate a strategy from the power purchaser's perspective.

    Returns absolute-dollar metrics: total savings, pre‑buy prediction
    errors, decision‑quality ratios, purchaser Sharpe, and max drawdown.
    """
    prebuy = result[result["signal"] > 0]

    # -- Pre‑buy prediction quality (only hours where we acted) ---------
    if len(prebuy) > 0:
        prebuy_price_mae = float(
            (prebuy[pred_col] - prebuy["actual"]).abs().mean()
        )
        prebuy_price_rmse = float(
            ((prebuy[pred_col] - prebuy["actual"]) ** 2).mean() ** 0.5
        )
        prebuy_price_mape = mean_absolute_percentage_error(
            prebuy["actual"], prebuy[pred_col]
        )
        prebuy_savings_mae = float(prebuy["savings"].abs().mean())
    else:
        prebuy_price_mae = prebuy_price_rmse = prebuy_price_mape = 0.0
        prebuy_savings_mae = 0.0

    # -- Cost / savings -------------------------------------------------
    total_savings = float(result["savings"].sum())
    total_baseline = float(result["baseline_cost"].sum())
    total_prebuy_cost = float(result["prebuy_cost"].sum())
    total_spot_cost = float(result["spot_cost"].sum())
    prebuy_mwh = float(
        (result["signal"] * result.get("forecast_zonal_load", 1.0)).sum()
    )

    # -- Decision quality ------------------------------------------------
    if len(prebuy) > 0:
        correct_rate = float((prebuy["savings"] > 0).mean())
        avg_savings_per_mwh = float(prebuy["savings_per_mwh"].mean())
    else:
        correct_rate = 0.0
        avg_savings_per_mwh = 0.0

    best_saving = float(result["savings"].max())
    worst_saving = float(result["savings"].min())

    # -- Risk / return (purchaser view) ----------------------------------
    p_sharpe = purchaser_sharpe(result)
    dd = purchaser_max_drawdown(result)

    return {
        # Prediction quality (pre‑buy only)
        "prebuy_price_mae": prebuy_price_mae,
        "prebuy_price_rmse": prebuy_price_rmse,
        "prebuy_price_mape": prebuy_price_mape,
        "prebuy_savings_mae": prebuy_savings_mae,
        # Cost breakdown ($)
        "total_baseline_cost": total_baseline,
        "total_prebuy_cost": total_prebuy_cost,
        "total_spot_cost": total_spot_cost,
        "total_savings": total_savings,
        # Savings ratios
        "savings_rate": total_savings / total_baseline if total_baseline else 0.0,
        "avg_savings_per_mwh": avg_savings_per_mwh,
        # Decision quality
        "prebuy_hours": float(len(prebuy)),
        "prebuy_ratio": float(result["signal"].mean()),
        "correct_rate": correct_rate,
        "best_single_saving": best_saving,
        "worst_single_saving": worst_saving,
        # Purchaser risk / return
        "purchaser_sharpe": p_sharpe,
        "max_drawdown": dd["max_drawdown"],
        "max_dd_pct": dd["max_dd_pct"],
        # Parameters
        "strategy_quantile": float(int(pred_col[1:]) / 100),
        "threshold": threshold,
    }


def purchaser_dd_report(result: pd.DataFrame) -> str:
    """Return a human‑readable max‑drawdown summary (multi‑line string)."""
    dd = purchaser_max_drawdown(result)
    lines = [
        f"  Max drawdown:       ${dd['max_drawdown']:,.0f}  ({dd['max_dd_pct']:.4%} of baseline)",
        f"  DD peak   (pre-high): {dd['dd_peak_time']}",
        f"  DD trough  (lowest):  {dd['dd_trough_time']}",
    ]
    if dd["dd_recovery_time"]:
        lines.append(f"  DD recovered at:     {dd['dd_recovery_time']}")
    else:
        lines.append("  DD recovery:         (not yet recovered within backtest window)")
    return "\n".join(lines)
