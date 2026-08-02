from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "is_peak_hour",
    "forecast_total_load",
    "forecast_zonal_load",
    "load_ratio",
    "total_load_lag_24",
    "zonal_load_lag_24",
    "total_load_change_24",
    "zonal_load_change_24",
    "price_lag_24",
    "price_lag_48",
    "price_lag_168",
    "price_roll_mean_24",
    "price_roll_mean_168",
    "price_roll_std_168",
    "price_same_hour_mean_4w",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build day-ahead features.

    The forecast target is all 24 hours of a target day. Price-based features
    therefore start at lag 24, and rolling price features are computed from
    price.shift(24), so no target-day actual price can leak into features.
    """
    frames = []
    for _, group in df.groupby("zone_id", sort=False):
        g = group.sort_values("timestamp").copy()

        # 时间特征
        ts = g["timestamp"]
        g["hour"] = ts.dt.hour
        g["dayofweek"] = ts.dt.dayofweek
        g["month"] = ts.dt.month
        g["is_weekend"] = (g["dayofweek"] >= 5).astype(int)
        g["is_peak_hour"] = g["hour"].between(7, 22).astype(int)

        # 负荷特征
        g["load_ratio"] = g["forecast_zonal_load"] / g["forecast_total_load"].replace(0, np.nan)
        g["total_load_lag_24"] = g["forecast_total_load"].shift(24)
        g["zonal_load_lag_24"] = g["forecast_zonal_load"].shift(24)
        g["total_load_change_24"] = g["forecast_total_load"] / g["total_load_lag_24"] - 1.0
        g["zonal_load_change_24"] = g["forecast_zonal_load"] / g["zonal_load_lag_24"] - 1.0

        # 价格特征
        price = g["zonal_price"]
        price_safe = price.shift(24)
        g["price_lag_24"] = price.shift(24)
        g["price_lag_48"] = price.shift(48)
        g["price_lag_168"] = price.shift(168)
        g["price_roll_mean_24"] = price_safe.rolling(24).mean()
        g["price_roll_mean_168"] = price_safe.rolling(168).mean()
        g["price_roll_std_168"] = price_safe.rolling(168).std()
        g["price_same_hour_mean_4w"] = (
            price.shift(24)
            .groupby(g["hour"])
            .transform(lambda s: s.rolling(28, min_periods=7).mean())
        )
        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["timestamp"].dt.normalize()
    return out


def modeling_frame(df: pd.DataFrame) -> pd.DataFrame:
    featured = add_features(df)
    return featured.dropna(subset=FEATURE_COLUMNS + ["zonal_price"]).reset_index(drop=True)

