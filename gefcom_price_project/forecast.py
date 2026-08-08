from __future__ import annotations

import pandas as pd

from .features import FEATURE_COLUMNS, modeling_frame
from .models import predict_quantiles, train_quantile_models
from .strategy import apply_threshold_strategy


def forecast_target_day_from_frame(
    frame: pd.DataFrame,
    target_date: str,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    strategy_quantile: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
    random_state: int = 42,
    apply_strategy: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    target_day = pd.Timestamp(target_date).normalize()

    train = frame[frame["date"] < target_day].copy()
    test = frame[frame["date"] == target_day].copy()
    if train.empty:
        raise ValueError(f"No training rows before target date {target_date}")
    if len(test) != 24:
        raise ValueError(f"Expected 24 test rows for {target_date}, got {len(test)}")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["zonal_price"]
    X_test = test[FEATURE_COLUMNS]

    models = train_quantile_models(X_train, y_train, quantiles, random_state=random_state)
    preds = predict_quantiles(models, X_test)

    base_cols = ["timestamp", "date", "hour", "zonal_price", "price_lag_24",
                 "forecast_zonal_load"]
    result = test[base_cols].copy()
    result = result.rename(columns={
        "zonal_price": "actual",
        "price_lag_24": "reference_price",
    })
    result = pd.concat(
        [result.reset_index(drop=True), preds.reset_index(drop=True)], axis=1
    )

    if apply_strategy:
        result = apply_threshold_strategy(
            result,
            pred_col=strategy_quantile,
            threshold=threshold,
            cost_bps=cost_bps,
        )

    metadata = {
        "target_date": target_date,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_start": train["timestamp"].min(),
        "train_end": train["timestamp"].max(),
        "feature_columns": FEATURE_COLUMNS,
    }
    return result, metadata


def forecast_target_day(
    raw_df: pd.DataFrame,
    target_date: str,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    strategy_quantile: str = "q50",
    threshold: float = 0.01,
    cost_bps: float = 5.0,
    random_state: int = 42,
    apply_strategy: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = modeling_frame(raw_df)
    return forecast_target_day_from_frame(
        frame,
        target_date=target_date,
        quantiles=quantiles,
        strategy_quantile=strategy_quantile,
        threshold=threshold,
        cost_bps=cost_bps,
        random_state=random_state,
        apply_strategy=apply_strategy,
    )
