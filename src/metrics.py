from __future__ import annotations

import numpy as np
import pandas as pd


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(200.0 * np.abs(y_true - y_pred) / denom))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def evaluate_predictions(
    pred_df: pd.DataFrame,
    y_col: str = "y",
    pred_col: str = "y_hat",
) -> dict:
    """
    Подсчет метрик по датафрейму предсказаний.
    Ожидаются колонки: y_col, pred_col.
    """
    y_true = pred_df[y_col].to_numpy(dtype=float)
    y_pred = pred_df[pred_col].to_numpy(dtype=float)
    return {"sMAPE": smape(y_true, y_pred), "MAE": mae(y_true, y_pred)}

