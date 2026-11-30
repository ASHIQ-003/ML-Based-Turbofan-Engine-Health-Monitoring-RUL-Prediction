"""Prognostics evaluation metrics: MAE, RMSE, R2, and NASA asymmetric score."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def nasa_asymmetric_penalties(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    early_denom: float = 13.0,
    late_denom: float = 10.0,
) -> np.ndarray:
    """Compute per-sample PHM08 asymmetric prognostic penalties.

    Error convention: d = y_pred - y_true.
    - d < 0 (early prediction: model under-estimates RUL) -> exp(-d / 13) - 1
    - d >= 0 (late prediction: model over-estimates RUL) -> exp(d / 10) - 1

    Note: Uses Figure 9 / standard PHM08 specification (denominator 10 penalizes
    late predictions more heavily than denominator 13 for early predictions).
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}")

    d = y_p - y_t
    # Guard against extreme exponential overflow during bad early experiments.
    scaled = np.where(d < 0.0, -d / early_denom, d / late_denom)
    return np.expm1(np.clip(scaled, a_min=None, a_max=50.0))


def nasa_asymmetric_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    early_denom: float = 13.0,
    late_denom: float = 10.0,
) -> float:
    """Return total PHM08 asymmetric score across all evaluated instances."""
    penalties = nasa_asymmetric_penalties(
        y_true, y_pred, early_denom=early_denom, late_denom=late_denom
    )
    return float(np.sum(penalties))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    early_denom: float = 13.0,
    late_denom: float = 10.0,
) -> dict[str, float]:
    """Compute complete regression and prognostics evaluation metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    d = y_p - y_t
    penalties = nasa_asymmetric_penalties(
        y_t, y_p, early_denom=early_denom, late_denom=late_denom
    )
    return {
        "n_samples": int(len(y_t)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
        "nasa_score_total": float(np.sum(penalties)),
        "nasa_score_mean": float(np.mean(penalties)),
        "mean_bias": float(np.mean(d)),
        "late_prediction_rate": float(np.mean(d > 0.0)),
    }
