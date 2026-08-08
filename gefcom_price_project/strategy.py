from __future__ import annotations

import pandas as pd


def apply_threshold_strategy(
    forecast: pd.DataFrame,
    pred_col: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Apply threshold strategy from a power purchaser's perspective.

    A purchaser MUST buy ``forecast_zonal_load`` (MWh) for every hour of the
    target day.  The strategy decides *when* to buy:

    * signal = 1 → pre‑buy today at ``reference_price`` (lock in early)
    * signal = 0 → buy tomorrow at the realised ``actual`` price (spot)

    Savings = baseline_cost − total_cost, where baseline_cost assumes
    everything was bought on the spot market.
    """
    out = forecast.copy()

    # ── 1. Trading signal ────────────────────────────────────────────
    out["signal"] = (
        out[pred_col] > out["reference_price"] * (1.0 + threshold)
    ).astype(int)

    # ── 2. Load (MWh) ────────────────────────────────────────────────
    load = out.get("forecast_zonal_load", pd.Series(1.0, index=out.index))

    # ── 3. Purchaser cost accounting ($) ─────────────────────────────
    out["prebuy_cost"] = out["signal"] * load * out["reference_price"]
    out["spot_cost"] = (1 - out["signal"]) * load * out["actual"]
    out["baseline_cost"] = load * out["actual"]
    out["total_cost"] = out["prebuy_cost"] + out["spot_cost"]
    out["savings"] = out["baseline_cost"] - out["total_cost"]
    # Per‑MWh savings (only meaningful for pre‑buy hours)
    out["savings_per_mwh"] = out["savings"] / (
        (out["signal"] * load).replace(0, float("nan"))
    )

    # ── 4. Price‑difference columns for charting ──────────────────────
    out["price_diff"] = out["signal"] * (out["actual"] - out["reference_price"])
    out["price_diff_pct"] = (
        out["signal"]
        * (out["actual"] - out["reference_price"])
        / out["reference_price"].replace(0, float("nan"))
    )

    # ── 5. Backward‑compat percentage fields ─────────────────────────
    out["actual_return"] = out["actual"] / out["reference_price"] - 1.0
    out["cost"] = out["signal"] * cost_bps / 10_000.0
    out["strategy_return"] = out["signal"] * out["actual_return"] - out["cost"]
    out["baseline_return"] = out["actual_return"]
    out["spread_pnl"] = out["signal"] * (out["actual"] - out["reference_price"])
    out["cumulative_return"] = out["strategy_return"].fillna(0).cumsum()
    out["equity"] = 1.0 + out["cumulative_return"]
    return out
