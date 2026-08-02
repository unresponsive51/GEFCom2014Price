from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_quantile_model(quantile: float, random_state: int = 42) -> Pipeline:
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=120,
        max_leaf_nodes=31,
        learning_rate=0.06,
        min_samples_leaf=20,
        l2_regularization=0.01,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def train_quantile_models(
    X: pd.DataFrame,
    y: pd.Series,
    quantiles: tuple[float, ...],
    random_state: int = 42,
) -> dict[str, Pipeline]:
    models = {}
    for q in quantiles:
        label = f"q{int(round(q * 100)):02d}"
        model = make_quantile_model(q, random_state=random_state)
        model.fit(X, y)
        models[label] = model
    return models


def predict_quantiles(models: dict[str, Pipeline], X: pd.DataFrame) -> pd.DataFrame:
    pred = {name: model.predict(X) for name, model in models.items()}
    out = pd.DataFrame(pred, index=X.index)

    # Keep quantile columns monotonic for downstream strategy logic.
    ordered = sorted(out.columns, key=lambda c: int(c[1:]))
    values = np.maximum.accumulate(out[ordered].to_numpy(), axis=1)
    out.loc[:, ordered] = values
    return out
