from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler


def load_m4_subset(
    data_dir: str | Path,
    group: str = "Daily",
    n_series: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Загружает M4 и оставляет подвыборку рядов в длинном формате.

    Ожидаемый формат на выходе: unique_id, ds, y.
    """
    try:
        from datasetsforecast.m4 import M4
    except ImportError as exc:
        raise ImportError(
            "Не найден пакет datasetsforecast. Установите зависимости из requirements.txt."
        ) from exc

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    loaded = M4.load(directory=str(data_dir), group=group)
    if isinstance(loaded, tuple):
        df = loaded[0]
    else:
        df = loaded

    expected_cols = {"unique_id", "ds", "y"}
    missing = expected_cols.difference(df.columns)
    if missing:
        raise ValueError(f"В данных M4 не хватает колонок: {missing}")

    df = df[["unique_id", "ds", "y"]].copy()
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # У части датасетов "ds" может быть строкой/датой. Для унификации используем
    # целочисленный индекс внутри ряда: это упрощает rolling-валидацию и прогноз.
    df["ds"] = df.groupby("unique_id").cumcount()

    rng = np.random.default_rng(seed)
    ids = np.array(df["unique_id"].unique())
    if len(ids) < n_series:
        raise ValueError(f"В группе {group} только {len(ids)} рядов, нужно {n_series}.")
    chosen_ids = rng.choice(ids, size=n_series, replace=False)
    subset = df[df["unique_id"].isin(chosen_ids)].copy()
    subset = subset.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    return subset


def make_rolling_windows(
    df: pd.DataFrame,
    h: int,
    n_windows: int,
    min_train_size: int,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Формирует окна rolling-origin отдельно по каждому ряду.

    Возвращает список пар (train_df, test_df) длиной n_windows.
    """
    if n_windows < 1:
        raise ValueError("n_windows должен быть >= 1.")
    if h < 1:
        raise ValueError("h должен быть >= 1.")

    windows: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    grouped = list(df.groupby("unique_id", sort=False))

    for win_idx in range(n_windows):
        train_parts: List[pd.DataFrame] = []
        test_parts: List[pd.DataFrame] = []

        for uid, group in grouped:
            g = group.sort_values("ds").reset_index(drop=True)
            total_len = len(g)
            test_end = total_len - 1 - (n_windows - 1 - win_idx) * h
            test_start = test_end - h + 1

            if test_start < min_train_size:
                continue
            if test_end >= total_len:
                continue

            train = g.iloc[:test_start].copy()
            test = g.iloc[test_start : test_end + 1].copy()
            if len(test) != h:
                continue

            train_parts.append(train)
            test_parts.append(test)

        if not train_parts or not test_parts:
            raise ValueError(
                "Не удалось собрать rolling-окна. Уменьшите n_windows/h или min_train_size."
            )

        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)
        windows.append((train_df, test_df))

    return windows


@dataclass
class PerSeriesScaler:
    """
    Скейлер по каждому ряду отдельно.

    Поддерживаемые режимы:
    - no_scaling
    - StandardScaling
    - RobustScaling
    - QuantileScaling
    """

    mode: str = "no_scaling"
    random_state: int = 42
    scalers: Dict[str, object] | None = None

    def fit(self, train_df: pd.DataFrame) -> "PerSeriesScaler":
        self.scalers = {}
        if self.mode == "no_scaling":
            return self

        for uid, g in train_df.groupby("unique_id", sort=False):
            values = g["y"].to_numpy(dtype=float).reshape(-1, 1)
            if self.mode == "StandardScaling":
                scaler = StandardScaler()
            elif self.mode == "RobustScaling":
                scaler = RobustScaler()
            elif self.mode == "QuantileScaling":
                n_q = min(200, len(values))
                scaler = QuantileTransformer(
                    n_quantiles=max(10, n_q),
                    output_distribution="normal",
                    random_state=self.random_state,
                )
            else:
                raise ValueError(f"Неизвестный режим scaling: {self.mode}")

            scaler.fit(values)
            self.scalers[str(uid)] = scaler
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mode == "no_scaling":
            return df.copy()
        if self.scalers is None:
            raise RuntimeError("Сначала вызовите fit().")

        parts: List[pd.DataFrame] = []
        for uid, g in df.groupby("unique_id", sort=False):
            uid_key = str(uid)
            if uid_key not in self.scalers:
                raise KeyError(f"Для ряда {uid} нет fitted scaler.")
            scaler = self.scalers[uid_key]
            out = g.copy()
            # Передаем numpy-массив, чтобы не получать предупреждение о feature names.
            values = out["y"].to_numpy(dtype=float).reshape(-1, 1)
            out["y"] = scaler.transform(values).ravel()
            parts.append(out)
        return pd.concat(parts, ignore_index=True)

    def inverse_values(self, unique_ids: Iterable[str], values: np.ndarray) -> np.ndarray:
        if self.mode == "no_scaling":
            return np.asarray(values, dtype=float)
        if self.scalers is None:
            raise RuntimeError("Сначала вызовите fit().")

        uids = list(unique_ids)
        arr = np.asarray(values, dtype=float).reshape(-1, 1)
        restored = np.empty_like(arr, dtype=float)
        for i, uid in enumerate(uids):
            scaler = self.scalers[str(uid)]
            restored[i, 0] = scaler.inverse_transform(arr[i : i + 1, :])[0, 0]
        return restored.ravel()

