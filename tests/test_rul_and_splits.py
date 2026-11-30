"""Tests for RUL labeling and strict engine-disjoint data splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turboguard.data.rul import add_training_rul, build_test_last_cycle_targets
from turboguard.data.splits import (
    assert_engine_disjoint,
    engine_disjoint_split,
    engine_group_kfold,
)


def _synthetic_fleet(n_engines: int = 20, base_len: int = 150) -> pd.DataFrame:
    rows = []
    for unit in range(1, n_engines + 1):
        length = base_len + unit * 3
        for cyc in range(1, length + 1):
            rows.append({"unit_id": unit, "cycle": cyc, "s2": float(cyc)})
    return pd.DataFrame(rows)


def test_training_rul_uncapped_and_capped() -> None:
    df = _synthetic_fleet(n_engines=3, base_len=140)
    raw = add_training_rul(df, cap=None)
    capped = add_training_rul(df, cap=125)

    # Unit 1 has length 143 -> max RUL uncapped is 142, capped is 125; cycle 143 -> RUL 0.
    u1_raw = raw[raw["unit_id"] == 1]
    u1_cap = capped[capped["unit_id"] == 1]
    assert u1_raw.iloc[0]["rul"] == 142
    assert u1_raw.iloc[-1]["rul"] == 0
    assert u1_cap.iloc[0]["rul"] == 125
    assert u1_cap.iloc[-1]["rul"] == 0
    assert "rul" not in df.columns  # Must not mutate caller DataFrame.


def test_test_last_cycle_alignment() -> None:
    df = _synthetic_fleet(n_engines=4, base_len=10)
    rul = pd.Series([50, 20, 80, 10], index=[1, 2, 3, 4], name="rul")
    last_rows, aligned = build_test_last_cycle_targets(df, rul, cap=None)
    assert list(last_rows["unit_id"]) == [1, 2, 3, 4]
    assert list(aligned) == [50, 20, 80, 10]


def test_engine_disjoint_split_and_kfold_zero_leakage() -> None:
    df = _synthetic_fleet(n_engines=25, base_len=30)
    tr, va = engine_disjoint_split(df, val_fraction=0.20, seed=42)
    assert set(tr["unit_id"]).isdisjoint(set(va["unit_id"]))
    assert tr["unit_id"].nunique() + va["unit_id"].nunique() == 25

    # Reproducibility check with identical seed.
    tr2, va2 = engine_disjoint_split(df, val_fraction=0.20, seed=42)
    assert sorted(tr["unit_id"].unique()) == sorted(tr2["unit_id"].unique())

    seen_val_units: set[int] = set()
    for _, tr_idx, va_idx in engine_group_kfold(df, n_splits=5):
        tr_u = set(df.iloc[tr_idx]["unit_id"].unique())
        va_u = set(df.iloc[va_idx]["unit_id"].unique())
        assert tr_u.isdisjoint(va_u)
        seen_val_units.update(va_u)
    assert len(seen_val_units) == 25


def test_assert_engine_disjoint_raises_on_overlap() -> None:
    with pytest.raises(AssertionError, match="Data leakage detected"):
        assert_engine_disjoint(np.array([1, 2, 3]), np.array([3, 4, 5]))
