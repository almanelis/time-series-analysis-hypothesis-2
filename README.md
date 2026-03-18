# HW3: Проверка гипотезы о нормализации

Проект по курсу анализа временных рядов (HSE).

## 1) Постановка задачи

Проверяется гипотеза:
**нормализация по рядам сильнее помогает глобальной DL-модели, чем глобальной ML-модели и бейзлайнам**.

Сравнение проводится на рядах с единым протоколом валидации и едиными метриками.

## 2) Данные и экспериментальный протокол

- Источник данных: `M4 Daily`, подвыборка `150` рядов.
- Горизонт прогноза: `H=14`.
- Валидация: rolling/backtesting, `3` окна.
- Метрики (в исходной шкале после inverse transform):
  - `sMAPE`
  - `MAE`
- Режимы нормализации:
  - `no_scaling`
  - `StandardScaling`
  - `QuantileScaling`
  - `RobustScaling`

Почему именно `sMAPE + MAE`:
- `sMAPE` удобно сравнивает ряды разных масштабов;
- `MAE` показывает ошибку в исходных единицах таргета;
- вместе дают устойчивую и интерпретируемую оценку.

## 3) Использованные модели

### Бейзлайны
- `Naive`
- `SeasonalNaive`
- `AutoTheta`
- `AutoETS`

### Основные модели
- ML: `CatBoost`
- DL: `PatchTST`

## 4) Структура проекта

- `notebooks/01_data_and_protocol.ipynb` — загрузка M4, фиксация сплитов и протокола.
- `notebooks/02_baselines.ipynb` — обязательные бейзлайны.
- `notebooks/03_ml_catboost_scaling.ipynb` — CatBoost в 4 режимах scaling.
- `notebooks/04_dl_patchtst_scaling.ipynb` — PatchTST в 4 режимах scaling.
- `notebooks/05_final_analysis.ipynb` — сводная таблица, графики, финальные выводы.
- `src/` — переиспользуемые функции (`data_utils`, `metrics`, `baselines`, `models_ml`, `models_dl`).
- `results/` — метрики, предсказания и артефакты анализа.

## 5) Быстрый запуск
### Вариант A: Poetry (рекомендуется)

Требуется Python `3.11` или `3.12`.

```bash
poetry env use /usr/local/bin/python3.12
poetry install
```

### Вариант B: pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 6) Порядок запуска ноутбуков

Запуск по порядку:

1. `notebooks/01_data_and_protocol.ipynb`
2. `notebooks/02_baselines.ipynb`
3. `notebooks/03_ml_catboost_scaling.ipynb`
4. `notebooks/04_dl_patchtst_scaling.ipynb`
5. `notebooks/05_final_analysis.ipynb`

## 7) Какие артефакты должны появиться

Обязательные итоговые файлы:

- `results/protocol_summary.csv`
- `results/baselines_metrics.csv`
- `results/ml_metrics.csv`
- `results/dl_metrics.csv`
- `results/final_metrics_all.csv`

Также:
- предсказания по окнам в `results/preds/`.

## 8) Краткий итог по текущим результатам

- Baseline: лучший `Naive` (очень близко `AutoTheta`).
- ML (`CatBoost`): `StandardScaling` улучшает качество относительно `no_scaling`.
- DL (`PatchTST`): `no_scaling`, `StandardScaling`, `RobustScaling` близки; `QuantileScaling` ухудшает качество.

Вывод по гипотезе:
**гипотеза "нормализация сильнее помогает DL" на текущем эксперименте не подтверждается**.
