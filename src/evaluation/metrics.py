"""Evaluation metrics for aspect-based sentiment regression.

For every aspect we compute MAE, RMSE and R2; we also report macro averages
(mean across aspects). Results are returned as tidy ``pandas`` objects suitable
for CSV / LaTeX export and plotting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.common.constants import ASPECTS


def per_aspect_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Return a per-aspect metrics table (rows = aspects, cols = MAE/RMSE/R2)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")

    records = []
    for j, aspect in enumerate(ASPECTS):
        yt, yp = y_true[:, j], y_pred[:, j]
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        records.append(
            {
                "aspect": aspect,
                "MAE": float(mean_absolute_error(yt, yp)),
                "RMSE": rmse,
                "R2": float(r2_score(yt, yp)) if np.var(yt) > 1e-12 else float("nan"),
            }
        )
    return pd.DataFrame(records).set_index("aspect")


def macro_metrics(per_aspect: pd.DataFrame) -> dict[str, float]:
    """Macro-averaged metrics across aspects (Average MAE / RMSE / R2)."""
    return {
        "avg_MAE": float(per_aspect["MAE"].mean()),
        "avg_RMSE": float(per_aspect["RMSE"].mean()),
        "avg_R2": float(per_aspect["R2"].mean(skipna=True)),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Convenience wrapper returning ``(per_aspect_df, macro_dict)``."""
    pa = per_aspect_metrics(y_true, y_pred)
    return pa, macro_metrics(pa)


def bootstrap_macro_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap mean and 95% CI for macro MAE (used in Experiment B)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    n = len(y_true)
    abs_err = np.abs(y_true - y_pred).mean(axis=1)  # per-sample macro MAE
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = abs_err[idx].mean()
    return float(abs_err.mean()), float(np.percentile(stats, 2.5)), float(
        np.percentile(stats, 97.5)
    )
