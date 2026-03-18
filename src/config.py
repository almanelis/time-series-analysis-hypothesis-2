from __future__ import annotations


PROJECT_CONFIG = {
    "seed": 42,
    "m4_group": "Daily",
    "n_series": 150,
    "horizon": 14,
    "n_windows": 3,
    "min_train_size": 120,
    "season_length": 7,
    "scaling_modes": [
        "no_scaling",
        "StandardScaling",
        "QuantileScaling",
        "RobustScaling",
    ],
}

