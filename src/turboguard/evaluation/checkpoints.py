"""Early-lifecycle and fixed-cycle checkpoint evaluation with strict causal truncation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from turboguard.evaluation.metrics import evaluate_predictions


def truncate_at_life_fraction(
    df: pd.DataFrame,
    fraction: float,
    rul_cap: int | None = 125,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Retrospectively truncate each engine at floor(fraction * T_max).

    Uses T_max ONLY to determine the retrospective truncation cycle and ground-truth
    remaining life at that cycle. The returned `truncated_df` physically excludes all
    rows with cycle > t_ckpt so no future sensor readings can reach feature builders.

    Returns:
        truncated_df: Full trajectory prefixes (cycle <= t_ckpt) for feature/sequence construction.
        ckpt_rows: Final row (cycle == t_ckpt) per engine, sorted by unit_id.
        y_capped: Ground-truth RUL at t_ckpt capped at `rul_cap` (if not None).
        y_uncapped: Uncapped ground-truth RUL at t_ckpt.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    work = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    max_cycles = work.groupby("unit_id")["cycle"].transform("max").to_numpy(dtype=np.int64)
    ckpt_cycles = np.maximum(1, np.floor(fraction * max_cycles).astype(np.int64))

    mask = work["cycle"].to_numpy(dtype=np.int64) <= ckpt_cycles
    truncated_df = work.loc[mask].copy().reset_index(drop=True)

    # Extract the exact checkpoint row (last row per engine in truncated_df)
    ckpt_max = truncated_df.groupby("unit_id")["cycle"].transform("max").to_numpy(dtype=np.int64)
    ckpt_rows = truncated_df.loc[truncated_df["cycle"].to_numpy(dtype=np.int64) == ckpt_max].copy().reset_index(drop=True)

    # True RUL at t_ckpt = T_max - t_ckpt
    engine_tmax = work.groupby("unit_id")["cycle"].max()
    t_max_per_ckpt = ckpt_rows["unit_id"].map(engine_tmax).to_numpy(dtype=np.float64)
    y_uncapped = t_max_per_ckpt - ckpt_rows["cycle"].to_numpy(dtype=np.float64)
    y_capped = np.clip(y_uncapped, a_min=0.0, a_max=float(rul_cap)) if rul_cap is not None else y_uncapped.copy()
    return truncated_df, ckpt_rows, y_capped, y_uncapped


def truncate_at_fixed_cycle(
    df: pd.DataFrame,
    target_cycle: int,
    rul_cap: int | None = 125,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Operationally interpretable truncation at a fixed operating cycle C.

    Includes all engines with T_max >= target_cycle and physically truncates their
    trajectories to cycle <= target_cycle prior to feature construction and inference.
    """
    if target_cycle < 1:
        raise ValueError(f"target_cycle must be >= 1, got {target_cycle}")

    work = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    engine_tmax = work.groupby("unit_id")["cycle"].max()
    eligible_units = engine_tmax[engine_tmax >= target_cycle].index.to_numpy()
    if len(eligible_units) == 0:
        empty = work.iloc[:0].copy()
        return empty, empty, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    sub = work.loc[work["unit_id"].isin(eligible_units)].copy()
    truncated_df = sub.loc[sub["cycle"] <= target_cycle].copy().reset_index(drop=True)
    ckpt_rows = truncated_df.loc[truncated_df["cycle"] == target_cycle].copy().reset_index(drop=True)

    t_max_per_ckpt = ckpt_rows["unit_id"].map(engine_tmax).to_numpy(dtype=np.float64)
    y_uncapped = t_max_per_ckpt - float(target_cycle)
    y_capped = np.clip(y_uncapped, a_min=0.0, a_max=float(rul_cap)) if rul_cap is not None else y_uncapped.copy()
    return truncated_df, ckpt_rows, y_capped, y_uncapped


def evaluate_checkpoint_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    early_denom: float = 13.0,
    late_denom: float = 10.0,
) -> dict[str, float]:
    """Evaluate point predictions at a checkpoint, guarding against empty/zero-variance sets."""
    if len(y_true) == 0:
        return {
            "n_samples": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "nasa_score_total": float("nan"),
            "nasa_score_mean": float("nan"),
            "mean_bias": float("nan"),
            "late_prediction_rate": float("nan"),
        }
    return evaluate_predictions(y_true, y_pred, early_denom=early_denom, late_denom=late_denom)


def run_checkpoint_inference(
    df: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    life_fractions: list[float],
    fixed_cycles: list[int],
    rul_cap: int = 125,
) -> list[dict[str, Any]]:
    """Run strictly causal checkpoint inference for both life-fraction and fixed-cycle checkpoints."""
    results: list[dict[str, Any]] = []

    for frac in life_fractions:
        trunc_df, ckpt_rows, y_cap, y_uncap = truncate_at_life_fraction(df, frac, rul_cap=rul_cap)
        preds_all = np.asarray(predict_fn(trunc_df), dtype=np.float64)
        if len(preds_all) != len(trunc_df):
            raise ValueError("predict_fn must return one prediction per row of truncated_df")
        is_ckpt = (trunc_df["cycle"] == trunc_df.groupby("unit_id")["cycle"].transform("max")).to_numpy()
        y_pred = np.clip(preds_all[is_ckpt], a_min=0.0, a_max=None)
        results.append(
            {
                "checkpoint_type": "retrospective_life_fraction",
                "checkpoint_label": f"{int(round(frac * 100))}%",
                "checkpoint_value": float(frac),
                "unit_ids": ckpt_rows["unit_id"].to_numpy(dtype=np.int64),
                "cycles": ckpt_rows["cycle"].to_numpy(dtype=np.int64),
                "y_capped": y_cap,
                "y_uncapped": y_uncap,
                "y_pred": y_pred,
            }
        )

    for cyc in fixed_cycles:
        trunc_df, ckpt_rows, y_cap, y_uncap = truncate_at_fixed_cycle(df, cyc, rul_cap=rul_cap)
        if len(ckpt_rows) == 0:
            continue
        preds_all = np.asarray(predict_fn(trunc_df), dtype=np.float64)
        if len(preds_all) != len(trunc_df):
            raise ValueError("predict_fn must return one prediction per row of truncated_df")
        is_ckpt = (trunc_df["cycle"] == cyc).to_numpy()
        y_pred = np.clip(preds_all[is_ckpt], a_min=0.0, a_max=None)
        results.append(
            {
                "checkpoint_type": "fixed_operating_cycle",
                "checkpoint_label": f"cycle_{cyc}",
                "checkpoint_value": float(cyc),
                "unit_ids": ckpt_rows["unit_id"].to_numpy(dtype=np.int64),
                "cycles": ckpt_rows["cycle"].to_numpy(dtype=np.int64),
                "y_capped": y_cap,
                "y_uncapped": y_uncap,
                "y_pred": y_pred,
            }
        )

    return results
