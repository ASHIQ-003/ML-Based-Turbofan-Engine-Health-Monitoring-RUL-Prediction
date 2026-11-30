"""Strict engine-disjoint splitting utilities to prevent trajectory data leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from turboguard.data.ingest import load_subset


def assert_engine_disjoint(train_units: set[int] | np.ndarray, val_units: set[int] | np.ndarray) -> None:
    """Assert zero engine ID overlap between training and validation partitions."""
    overlap = set(map(int, train_units)).intersection(set(map(int, val_units)))
    if overlap:
        raise AssertionError(f"Data leakage detected! Overlapping unit_id(s): {sorted(overlap)}")


def engine_disjoint_split(
    df: pd.DataFrame,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly by unit_id so no engine appears in both partitions."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["unit_id"]))
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())
    return train_df, val_df


def engine_group_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield GroupKFold (fold_idx, train_idx, val_idx) grouped strictly by unit_id."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = df["unit_id"].to_numpy()
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        assert_engine_disjoint(groups[train_idx], groups[val_idx])
        yield fold_idx, train_idx, val_idx


def generate_split_manifests(
    raw_dir: str | Path = "data/raw",
    out_dir: str | Path = "data/processed/splits",
    subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004"),
    val_fraction: float = 0.20,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, dict]:
    """Persist deterministic engine-ID split manifests for reproducible experiments."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, dict] = {}

    for subset in subsets:
        train_df, _, _ = load_subset(subset, raw_dir=raw_dir)
        tr_df, va_df = engine_disjoint_split(train_df, val_fraction=val_fraction, seed=seed)
        tr_units = sorted(map(int, tr_df["unit_id"].unique()))
        va_units = sorted(map(int, va_df["unit_id"].unique()))
        assert_engine_disjoint(tr_units, va_units)

        folds: dict[str, dict[str, list[int]]] = {}
        for fold_idx, f_tr_idx, f_va_idx in engine_group_kfold(train_df, n_splits=n_folds):
            f_tr_units = sorted(map(int, train_df.iloc[f_tr_idx]["unit_id"].unique()))
            f_va_units = sorted(map(int, train_df.iloc[f_va_idx]["unit_id"].unique()))
            assert_engine_disjoint(f_tr_units, f_va_units)
            folds[f"fold_{fold_idx}"] = {
                "train_units": f_tr_units,
                "val_units": f_va_units,
            }

        manifest = {
            "subset": subset,
            "seed": seed,
            "val_fraction": val_fraction,
            "holdout": {
                "train_units": tr_units,
                "val_units": va_units,
            },
            "cv_folds": folds,
        }
        (target_dir / f"{subset}_splits.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        manifests[subset] = manifest
    return manifests
