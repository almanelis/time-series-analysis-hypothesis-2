from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from .metrics import evaluate_predictions


def summarize_window_result(
    pred_df: pd.DataFrame,
    model_class: str,
    model_name: str,
    scaling_mode: str,
    window_id: int,
) -> dict:
    metrics = evaluate_predictions(pred_df, y_col="y", pred_col="y_hat")
    return {
        "model_class": model_class,
        "model_name": model_name,
        "scaling_mode": scaling_mode,
        "window_id": window_id,
        "sMAPE": metrics["sMAPE"],
        "MAE": metrics["MAE"],
    }


def save_predictions(pred_df: pd.DataFrame, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(path, index=False)


def save_metrics_table(rows: List[dict], output_path: str | Path) -> pd.DataFrame:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df

