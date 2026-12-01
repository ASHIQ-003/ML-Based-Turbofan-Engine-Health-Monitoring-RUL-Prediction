"""Finite-sample split conformal prediction intervals calibrated on independent engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample split-conformal quantile ceil((n + 1)*(1 - alpha)) / n.

    Returns np.inf if (n + 1) * (1 - alpha) > n (insufficient calibration sample size).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(s[max(0, rank - 1)])


@dataclass
class SplitConformalCalibrator:
    """Split-conformal interval calibrator supporting standard and normalized residuals.

    Calibrated strictly on independent calibration engines (never training or test engines).
    """

    confidence_levels: tuple[float, ...] = (0.90, 0.95)
    normalized: bool = False
    scale_floor: float = 1.0
    n_cal_: int = field(default=0, init=False)
    quantiles_: dict[float, float] = field(default_factory=dict, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scale: np.ndarray | None = None,
    ) -> "SplitConformalCalibrator":
        """Fit conformal quantiles on independent calibration residuals."""
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred, dtype=np.float64)
        if y_t.shape != y_p.shape:
            raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}")

        abs_res = np.abs(y_t - y_p)
        if self.normalized:
            if scale is None:
                raise ValueError("`scale` must be provided when normalized=True.")
            sc = np.maximum(np.asarray(scale, dtype=np.float64), float(self.scale_floor))
            if sc.shape != y_t.shape:
                raise ValueError(f"Shape mismatch: scale={sc.shape}, y_true={y_t.shape}")
            scores = abs_res / sc
        else:
            scores = abs_res

        self.n_cal_ = int(len(scores))
        self.quantiles_ = {}
        for conf in self.confidence_levels:
            alpha = 1.0 - float(conf)
            self.quantiles_[float(conf)] = finite_sample_conformal_quantile(scores, alpha)
        self.is_fitted_ = True
        return self

    def predict_interval(
        self,
        y_pred: np.ndarray,
        confidence: float,
        scale: np.ndarray | None = None,
        clip_lower_zero: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) prediction intervals for `y_pred`."""
        if not self.is_fitted_:
            raise RuntimeError("SplitConformalCalibrator must be fitted before predict_interval().")
        conf_key = float(confidence)
        if conf_key not in self.quantiles_:
            raise KeyError(f"Confidence level {confidence} was not calibrated: {list(self.quantiles_)}")
        q = self.quantiles_[conf_key]
        y_p = np.asarray(y_pred, dtype=np.float64)

        if not np.isfinite(q):
            lower = np.zeros_like(y_p) if clip_lower_zero else np.full_like(y_p, -np.inf)
            upper = np.full_like(y_p, np.inf)
            return lower, upper

        if self.normalized:
            if scale is None:
                raise ValueError("`scale` must be provided when normalized=True.")
            sc = np.maximum(np.asarray(scale, dtype=np.float64), float(self.scale_floor))
            half_width = q * sc
        else:
            half_width = np.full_like(y_p, q)

        lower = y_p - half_width
        if clip_lower_zero:
            lower = np.maximum(lower, 0.0)
        upper = y_p + half_width
        return lower, upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_levels": list(self.confidence_levels),
            "normalized": bool(self.normalized),
            "scale_floor": float(self.scale_floor),
            "n_cal": int(self.n_cal_),
            "quantiles": {str(k): float(v) for k, v in self.quantiles_.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SplitConformalCalibrator":
        obj = cls(
            confidence_levels=tuple(float(c) for c in payload["confidence_levels"]),
            normalized=bool(payload["normalized"]),
            scale_floor=float(payload["scale_floor"]),
        )
        obj.n_cal_ = int(payload["n_cal"])
        obj.quantiles_ = {float(k): float(v) for k, v in payload["quantiles"].items()}
        obj.is_fitted_ = True
        return obj


def evaluate_intervals(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    """Compute PICP, MPIW, median width, and PINAW (width normalized by target range)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if len(y_t) == 0:
        return {
            "n_samples": 0,
            "picp": float("nan"),
            "mpiw": float("nan"),
            "median_width": float("nan"),
            "pinaw": float("nan"),
        }
    covered = (y_t >= lo) & (y_t <= hi)
    widths = hi - lo
    y_range = float(np.max(y_t) - np.min(y_t))
    pinaw = float(np.mean(widths) / y_range) if y_range > 0.0 and np.all(np.isfinite(widths)) else float("nan")
    return {
        "n_samples": int(len(y_t)),
        "picp": float(np.mean(covered)),
        "mpiw": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "pinaw": pinaw,
    }
