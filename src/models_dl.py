from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_utils import PerSeriesScaler


@dataclass
class PatchTSTConfig:
    h: int = 14
    input_size: int = 56
    max_steps: int = 400
    batch_size: int = 32
    learning_rate: float = 1e-3
    random_seed: int = 42


def _pick_patchtst_prediction_column(fcst: pd.DataFrame) -> str:
    """
    Выбираем колонку прогноза и отбрасываем служебные поля индекса.
    """
    service_cols = {
        "unique_id",
        "ds",
        "index",
        "level_0",
        "level_1",
        "level_2",
    }
    candidates = [c for c in fcst.columns if c not in service_cols]
    if not candidates:
        raise ValueError(
            "Не найдена колонка прогноза PatchTST. "
            f"Доступные колонки: {list(fcst.columns)}"
        )

    # Сначала пробуем колонку с названием модели.
    preferred = [c for c in candidates if "patchtst" in str(c).lower()]
    pred_col = preferred[0] if preferred else candidates[-1]

    # Fail-fast: если выбранная колонка похожа на индекс (0..N-1), это ошибка.
    values = pd.to_numeric(fcst[pred_col], errors="coerce").to_numpy()
    if np.isnan(values).any():
        raise ValueError(
            f"Колонка '{pred_col}' нечисловая или содержит NaN после predict(). "
            "Проверьте формат вывода NeuralForecast."
        )
    if len(values) > 3:
        diffs = np.diff(values[: min(20, len(values))])
        if np.allclose(diffs, 1.0, atol=1e-9):
            raise ValueError(
                f"Колонка '{pred_col}' похожа на служебный индекс, а не на прогноз. "
                f"Колонки predict(): {list(fcst.columns)}"
            )

    return pred_col


def _align_patchtst_forecast(pred_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    merged = test_df.merge(pred_df, on=["unique_id", "ds"], how="left")
    if merged["y_hat"].notna().all():
        return merged[["unique_id", "ds", "y", "y_hat"]]

    p = pred_df.copy()
    p["step"] = p.groupby("unique_id", sort=False).cumcount()
    t = test_df.copy()
    t["step"] = t.groupby("unique_id", sort=False).cumcount()
    aligned = t.merge(p[["unique_id", "step", "y_hat"]], on=["unique_id", "step"], how="left")
    return aligned[["unique_id", "ds", "y", "y_hat"]]


def run_patchtst_window(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaling_mode: str,
    config: PatchTSTConfig | None = None,
) -> pd.DataFrame:
    """
    Обучает PatchTST на одном окне и возвращает прогнозы в исходной шкале.
    """
    try:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import PatchTST
    except ImportError as exc:
        raise ImportError(
            "Не найден neuralforecast. Установите зависимости из requirements.txt."
        ) from exc

    cfg = config or PatchTSTConfig()
    scaler = PerSeriesScaler(mode=scaling_mode, random_state=cfg.random_seed)
    scaler.fit(train_df)
    train_scaled = scaler.transform(train_df)

    model = PatchTST(
        h=cfg.h,
        input_size=cfg.input_size,
        max_steps=cfg.max_steps,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        random_seed=cfg.random_seed,
        scaler_type="identity",  # скейлинг делаем вручную и одинаково для всех режимов
        # Уменьшаем шумный вывод в ноутбуках.
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    nf = NeuralForecast(models=[model], freq=1)
    nf.fit(df=train_scaled[["unique_id", "ds", "y"]])
    fcst = nf.predict().reset_index()

    pred_col = _pick_patchtst_prediction_column(fcst)

    out = fcst[["unique_id", "ds", pred_col]].rename(columns={pred_col: "y_hat"}).copy()
    out["y_hat"] = scaler.inverse_values(out["unique_id"].tolist(), out["y_hat"].to_numpy())
    aligned = _align_patchtst_forecast(out, test_df)
    return aligned

