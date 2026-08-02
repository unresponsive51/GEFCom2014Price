from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "ZONEID",
        "timestamp",
        "Forecasted Total Load",
        "Forecasted Zonal Load",
        "Zonal Price",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], format="%m%d%Y %H:%M")
    out = out.rename(
        columns={
            "ZONEID": "zone_id",
            "Forecasted Total Load": "forecast_total_load",
            "Forecasted Zonal Load": "forecast_zonal_load",
            "Zonal Price": "zonal_price",
        }
    )
    out = out.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
    if out.isna().any().any():
        null_counts = out.isna().sum()
        raise ValueError(f"Dataset contains missing values:\n{null_counts[null_counts > 0]}")
    return out


def available_dates(df: pd.DataFrame) -> pd.Series:
    return pd.Series(sorted(df["timestamp"].dt.normalize().unique()))

