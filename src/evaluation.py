from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

try:
    from . import config
except ImportError:
    import config


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(100.0 * np.mean(np.abs((y_true - y_pred) / y_true)))


def all_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }


def get_outer_splits(n_samples: int, n_splits: int = config.N_SPLITS, seed: int = config.SEED):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.arange(n_samples)))


def get_inner_split(n_train: int, val_fraction: float = config.INNER_VAL_FRACTION,
                    seed: int = config.SEED):
    kf = KFold(n_splits=int(round(1.0 / val_fraction)), shuffle=True, random_state=seed)
    tr, va = next(iter(kf.split(np.arange(n_train))))
    return tr, va


def summarize(name: str, metric_dicts: list[dict]) -> dict:
    out = {"model": name}
    for key in metric_dicts[0]:
        vals = np.array([m[key] for m in metric_dicts])
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std())
    return out
