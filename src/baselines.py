from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _align_with_test(
    forecast_df: pd.DataFrame,
    test_df: pd.DataFrame,
    value_col: str,
) -> pd.DataFrame:
    """
    Пытаемся выровнять прогноз по (unique_id, ds), а если не получилось —
    по порядку шагов внутри каждого ряда.
    """
    merged = test_df.merge(
        forecast_df[["unique_id", "ds", value_col]],
        on=["unique_id", "ds"],
        how="left",
    )
    if merged[value_col].notna().all():
        return merged.rename(columns={value_col: "y_hat"})

    pred = forecast_df[["unique_id", value_col]].copy()
    pred["step"] = pred.groupby("unique_id", sort=False).cumcount()

    target = test_df.copy()
    target["step"] = target.groupby("unique_id", sort=False).cumcount()
    aligned = target.merge(pred, on=["unique_id", "step"], how="left")
    return aligned.rename(columns={value_col: "y_hat"})


def run_baselines_for_window(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    h: int,
    season_length: int = 7,
    freq: int = 1,
) -> Dict[str, pd.DataFrame]:
    """
    Запускает обязательные бейзлайны на одном rolling-окне.
    Возвращает словарь model_name -> df с колонками unique_id, ds, y, y_hat.
    """
    try:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoETS, AutoTheta, Naive, SeasonalNaive
    except ImportError as exc:
        raise ImportError(
            "Не найден statsforecast. Установите зависимости из requirements.txt."
        ) from exc

    models = [
        ("Naive", Naive()),
        ("SeasonalNaive", SeasonalNaive(season_length=season_length)),
        ("AutoTheta", AutoTheta()),
        ("AutoETS", AutoETS(season_length=season_length, model="ZZZ")),
    ]

    outputs: Dict[str, pd.DataFrame] = {}
    for model_name, model_obj in models:
        try:
            sf = StatsForecast(models=[model_obj], freq=freq, n_jobs=-1)
            fcst = sf.forecast(df=train_df[["unique_id", "ds", "y"]], h=h)

            # У разных версий колонка может называться как класс/название модели.
            value_col = next(
                (c for c in fcst.columns if c not in {"unique_id", "ds"}), None
            )
            if value_col is None:
                raise ValueError(f"Не найдена колонка прогноза для {model_name}.")

            aligned = _align_with_test(fcst, test_df, value_col=value_col)
            aligned["model_name"] = model_name
            outputs[model_name] = aligned[["unique_id", "ds", "y", "y_hat", "model_name"]]
        except Exception:
            # Если модель неприменима к окну/рядам, сохраняем NaN и фиксируем это в анализе.
            fallback = test_df.copy()
            fallback["y_hat"] = np.nan
            fallback["model_name"] = model_name
            outputs[model_name] = fallback[["unique_id", "ds", "y", "y_hat", "model_name"]]

    return outputs

