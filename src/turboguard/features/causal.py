"""Strictly causal, past-only time-series feature engineering per engine unit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turboguard.config import SETTING_COLS


def _causal_rolling_slope(values: np.ndarray, window: int) -> np.ndarray:
    """Compute past-only OLS linear slope over trailing `window` cycles.

    At index i, uses exclusively `values[max(0, i - window + 1) : i + 1]`.
    """
    n = len(values)
    slopes = np.zeros(n, dtype=np.float64)
    # Precompute centered index vectors x and sum(x^2) for lengths 2..window.
    x_cache: dict[int, tuple[np.ndarray, float]] = {}
    for k in range(2, window + 1):
        x = np.arange(k, dtype=np.float64) - (k - 1) / 2.0
        x_cache[k] = (x, float(np.dot(x, x)))

    for i in range(1, n):
        start = max(0, i - window + 1)
        seg = values[start : i + 1]
        k = len(seg)
        x, denom = x_cache[k]
        slopes[i] = float(np.dot(x, seg - seg.mean()) / denom)
    return slopes


def _causal_init_drift(values: np.ndarray, baseline_cycles: int) -> np.ndarray:
    """Compute causal departure from engine's initial healthy cycles [1..baseline_cycles].

    At cycle t <= baseline_cycles, uses mean of cycles [1..t] only (no future bleed).
    """
    n = len(values)
    cumsum = np.cumsum(values, dtype=np.float64)
    idx = np.arange(1, n + 1, dtype=np.float64)
    expanding_mean = cumsum / idx
    if n <= baseline_cycles:
        return values - expanding_mean

    fixed_mean = expanding_mean[baseline_cycles - 1]
    baseline = np.empty(n, dtype=np.float64)
    baseline[:baseline_cycles] = expanding_mean[:baseline_cycles]
    baseline[baseline_cycles:] = fixed_mean
    return values - baseline


def build_feature_matrix(
    df: pd.DataFrame,
    sensor_cols: list[str],
    feature_mode: str = "causal_temporal",
    rolling_windows: tuple[int, ...] = (5, 15, 30),
    init_baseline_cycles: int = 10,
    include_cycle: bool = True,
) -> pd.DataFrame:
    """Build leakage-free feature matrix preserving original row index order.

    Supported modes:
    - "snapshot": current cycle, settings, and active sensors at cycle t.
    - "causal_baselined": snapshot + causal departure from each engine's initial baseline cycles.
    - "causal_temporal": snapshot + past-only rolling means, stds, OLS slopes, and init drift.
    """
    if feature_mode not in {"snapshot", "causal_baselined", "causal_temporal"}:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    # Sort safely inside a working copy, then restore original index at return.
    orig_index = df.index
    work = df.sort_values(["unit_id", "cycle"]).copy()

    base_cols: list[str] = []
    if include_cycle:
        base_cols.append("cycle")
    base_cols.extend(SETTING_COLS)
    base_cols.extend(sensor_cols)

    if feature_mode == "snapshot":
        return work[base_cols].loc[orig_index]

    feature_blocks: dict[str, np.ndarray] = {col: work[col].to_numpy(dtype=np.float64) for col in base_cols}

    # Pre-allocate output arrays aligned to sorted `work` rows.
    n_rows = len(work)
    for s in sensor_cols:
        if feature_mode == "causal_temporal":
            for w in rolling_windows:
                feature_blocks[f"{s}_rmean_{w}"] = np.empty(n_rows, dtype=np.float64)
                feature_blocks[f"{s}_rstd_{w}"] = np.empty(n_rows, dtype=np.float64)
            for w in rolling_windows:
                if w >= 10:
                    feature_blocks[f"{s}_slope_{w}"] = np.empty(n_rows, dtype=np.float64)
        feature_blocks[f"{s}_init_drift"] = np.empty(n_rows, dtype=np.float64)

    # Group strictly by unit_id so windows never cross engine boundaries.
    row_positions = np.arange(n_rows)
    work["_pos"] = row_positions
    for _, grp in work.groupby("unit_id", sort=False):
        pos = grp["_pos"].to_numpy()
        for s in sensor_cols:
            series = grp[s]
            vals = series.to_numpy(dtype=np.float64)
            if feature_mode == "causal_temporal":
                for w in rolling_windows:
                    rmean = series.rolling(window=w, min_periods=1).mean().to_numpy(dtype=np.float64)
                    rstd = series.rolling(window=w, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
                    feature_blocks[f"{s}_rmean_{w}"][pos] = rmean
                    feature_blocks[f"{s}_rstd_{w}"][pos] = rstd
                    if w >= 10:
                        feature_blocks[f"{s}_slope_{w}"][pos] = _causal_rolling_slope(vals, w)
            feature_blocks[f"{s}_init_drift"][pos] = _causal_init_drift(vals, init_baseline_cycles)

    feat_df = pd.DataFrame(feature_blocks, index=work.index)
    return feat_df.loc[orig_index]
