"""Model registry for reproducible baseline and tree-ensemble RUL regressors."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor


def build_model(model_name: str, model_spec: dict[str, Any], seed: int = 42) -> Any:
    """Instantiate a regression estimator from YAML configuration and random seed."""
    model_type = model_spec["type"]
    params = dict(model_spec.get("params", {}))

    if model_type == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if model_type == "linear_regression":
        return LinearRegression(**params)
    if model_type == "ridge":
        return Ridge(**params)
    if model_type == "random_forest":
        params.setdefault("random_state", seed)
        return RandomForestRegressor(**params)
    if model_type == "xgboost":
        params.setdefault("random_state", seed)
        return XGBRegressor(**params)
    if model_type == "lightgbm":
        params.setdefault("random_state", seed)
        return LGBMRegressor(**params)

    raise ValueError(f"Unknown model type '{model_type}' for '{model_name}'")
