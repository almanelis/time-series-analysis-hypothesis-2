from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .data_utils import PerSeriesScaler


def _safe_lag(values: List[float], lag: int) -> float:
    return float(values[-lag]) if len(values) >= lag else np.nan


def _build_features_from_history(history: List[float]) -> Dict[str, float]:
    feats = {
        "lag_1": _safe_lag(history, 1),
        "lag_2": _safe_lag(history, 2),
        "lag_7": _safe_lag(history, 7),
        "lag_14": _safe_lag(history, 14),
        "lag_28": _safe_lag(history, 28),
    }
    arr = np.array(history, dtype=float)
    feats["roll_mean_7"] = float(np.mean(arr[-7:])) if len(arr) >= 7 else np.nan
    feats["roll_std_7"] = float(np.std(arr[-7:])) if len(arr) >= 7 else np.nan
    feats["roll_mean_14"] = float(np.mean(arr[-14:])) if len(arr) >= 14 else np.nan
    return feats


def _make_train_table(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    rows: List[Dict[str, float]] = []
    targets: List[float] = []

    for _, g in train_df.groupby("unique_id", sort=False):
        values = g.sort_values("ds")["y"].tolist()
        for t in range(28, len(values)):
            history = values[:t]
            feat = _build_features_from_history(history)
            if any(np.isnan(v) for v in feat.values()):
                continue
            rows.append(feat)
            targets.append(float(values[t]))

    X = pd.DataFrame(rows)
    y = pd.Series(targets, name="target")
    return X, y


@dataclass
class CatBoostConfig:
    random_seed: int = 42
    iterations: int = 500
    depth: int = 6
    learning_rate: float = 0.05
    loss_function: str = "MAE"


def run_catboost_window(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaling_mode: str,
    config: CatBoostConfig | None = None,
) -> pd.DataFrame:
    """
    Обучает глобальный CatBoost на одном окне и делает рекурсивный прогноз на горизонт.
    Возвращает df с колонками: unique_id, ds, y, y_hat.
    """
    cfg = config or CatBoostConfig()

    scaler = PerSeriesScaler(mode=scaling_mode)
    scaler.fit(train_df)
    train_scaled = scaler.transform(train_df)

    X_train, y_train = _make_train_table(train_scaled)
    model = CatBoostRegressor(
        random_seed=cfg.random_seed,
        iterations=cfg.iterations,
        depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        loss_function=cfg.loss_function,
        verbose=False,
    )
    model.fit(X_train, y_train)

    pred_rows: List[Dict[str, float]] = []
    test_sorted = test_df.sort_values(["unique_id", "ds"]).copy()

    for uid, g_test in test_sorted.groupby("unique_id", sort=False):
        train_series = train_scaled[train_scaled["unique_id"] == uid].sort_values("ds")
        history = train_series["y"].tolist()

        for _, row in g_test.iterrows():
            feats = _build_features_from_history(history)
            X_next = pd.DataFrame([feats])
            y_scaled_pred = float(model.predict(X_next)[0])
            history.append(y_scaled_pred)

            y_pred = scaler.inverse_values([uid], np.array([y_scaled_pred]))[0]
            pred_rows.append(
                {
                    "unique_id": uid,
                    "ds": row["ds"],
                    "y": float(row["y"]),
                    "y_hat": float(y_pred),
                }
            )

    return pd.DataFrame(pred_rows)

