"""Remaining Useful Life (RUL) target generation helpers."""

from __future__ import annotations

import pandas as pd


def add_training_rul(df: pd.DataFrame, cap: int | None = 125) -> pd.DataFrame:
    """Compute training RUL = max_cycle(unit_id) - cycle, with optional upper cap.

    Returns a copy without modifying the input DataFrame.
    """
    if cap is not None and cap <= 0:
        raise ValueError(f"RUL cap must be positive or None, got {cap}")

    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    rul = max_cycle - out["cycle"]
    if cap is not None:
        rul = rul.clip(upper=cap)
    out["rul"] = rul
    return out


def build_test_last_cycle_targets(
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    cap: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract each test engine's final observed cycle aligned with ground-truth RUL."""
    last_rows = (
        test_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )
    aligned_rul = rul_series.loc[last_rows["unit_id"]].copy()
    aligned_rul.index = last_rows.index
    if cap is not None:
        if cap <= 0:
            raise ValueError(f"RUL cap must be positive or None, got {cap}")
        aligned_rul = aligned_rul.clip(upper=cap)
    return last_rows, aligned_rul


def add_test_full_trajectory_rul(
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    cap: int | None = None,
) -> pd.DataFrame:
    """Reconstruct per-cycle true RUL on test trajectories for diagnostic evaluation ONLY."""
    out = test_df.copy()
    max_observed = out.groupby("unit_id")["cycle"].transform("max")
    terminal_rul = out["unit_id"].map(rul_series)
    rul = terminal_rul + (max_observed - out["cycle"])
    if cap is not None:
        if cap <= 0:
            raise ValueError(f"RUL cap must be positive or None, got {cap}")
        rul = rul.clip(upper=cap)
    out["rul"] = rul
    return out
