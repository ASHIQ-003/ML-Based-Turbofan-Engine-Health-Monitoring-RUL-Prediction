"""SHAP global, sensor-grouped, and local error explanations for Stage 1 tree models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from turboguard.config import SENSOR_METADATA


def parse_feature_origin(feature_name: str) -> tuple[str, str]:
    """Map engineered feature column to (physical_group, transform_type)."""
    if feature_name == "cycle":
        return "cycle (Elapsed Cycles)", "cycle"
    if feature_name.startswith("setting_"):
        return f"{feature_name}", "setting"

    parts = feature_name.split("_")
    sensor = parts[0]
    info = SENSOR_METADATA.get(sensor)
    sensor_label = f"{sensor} ({info.symbol})" if info else sensor

    if len(parts) == 1:
        return sensor_label, "snapshot"
    if parts[1] == "rmean":
        return sensor_label, f"rolling_mean_{parts[2]}"
    if parts[1] == "rstd":
        return sensor_label, f"rolling_std_{parts[2]}"
    if parts[1] == "slope":
        return sensor_label, f"rolling_slope_{parts[2]}"
    if parts[1] == "init":
        return sensor_label, "init_drift"
    return sensor_label, "other"


def compute_tree_shap(
    model: Any,
    x_val: pd.DataFrame,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Compute TreeExplainer SHAP matrix on validation features.

    Returns (x_eval, shap_values, expected_value).
    """
    if max_samples is not None and len(x_val) > max_samples:
        x_eval = x_val.sample(n=max_samples, random_state=seed)
    else:
        x_eval = x_val

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(x_eval), dtype=np.float64)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return x_eval, shap_values, expected


def summarize_shap_attributions(
    feature_names: list[str],
    shap_values: np.ndarray,
) -> dict[str, Any]:
    """Aggregate mean |SHAP| at feature, physical-sensor, and transform-type levels."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total_importance = float(np.sum(mean_abs)) or 1.0

    rows = []
    for fname, val in zip(feature_names, mean_abs):
        sensor_group, transform_type = parse_feature_origin(fname)
        rows.append(
            {
                "feature": fname,
                "physical_group": sensor_group,
                "transform_type": transform_type,
                "mean_abs_shap": float(val),
                "share_pct": float(val / total_importance * 100.0),
            }
        )

    feat_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False)
    by_sensor = (
        feat_df.groupby("physical_group", as_index=False)[["mean_abs_shap", "share_pct"]]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    by_transform = (
        feat_df.groupby("transform_type", as_index=False)[["mean_abs_shap", "share_pct"]]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    return {
        "top_features": feat_df.head(20).to_dict(orient="records"),
        "by_physical_sensor": by_sensor.to_dict(orient="records"),
        "by_transform_type": by_transform.to_dict(orient="records"),
    }


def extract_local_case_explanation(
    x_eval_row: pd.Series,
    shap_row: np.ndarray,
    expected_value: float,
    y_true: float,
    y_pred: float,
    top_k: int = 8,
) -> dict[str, Any]:
    """Extract top positive and negative SHAP drivers for a single validation sample."""
    order = np.argsort(np.abs(shap_row))[::-1][:top_k]
    drivers = []
    for idx in order:
        fname = str(x_eval_row.index[idx])
        sensor_group, transform_type = parse_feature_origin(fname)
        drivers.append(
            {
                "feature": fname,
                "physical_group": sensor_group,
                "transform_type": transform_type,
                "scaled_value": float(x_eval_row.iloc[idx]),
                "shap_contribution": float(shap_row[idx]),
            }
        )
    return {
        "expected_value": float(expected_value),
        "true_rul": float(y_true),
        "predicted_rul": float(y_pred),
        "error": float(y_pred - y_true),
        "top_drivers": drivers,
    }
