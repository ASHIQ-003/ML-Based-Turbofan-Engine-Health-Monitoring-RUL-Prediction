"""Automated anti-leakage, boundary, and determinism tests for Stage 2A causal LSTM."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from turboguard.config import ALL_COLS, SENSOR_COLS
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.features.sequences import FoldSequencePreprocessor
from turboguard.models.lstm import LSTMSequenceRegressor, split_inner_train_es_units


def _make_synthetic_cmapss(n_engines: int = 8, cycles_per_engine: int = 50) -> "pd.DataFrame":
    import pandas as pd

    rng = np.random.default_rng(7)
    rows = []
    for uid in range(1, n_engines + 1):
        for cyc in range(1, cycles_per_engine + 1):
            row = {
                "unit_id": uid,
                "cycle": cyc,
                "setting_1": float(rng.normal(0.0, 0.002)),
                "setting_2": float(rng.normal(0.0, 0.0002)),
                "setting_3": 100.0,
            }
            for idx, s_col in enumerate(SENSOR_COLS):
                if s_col in {"s1", "s5"}:
                    row[s_col] = 518.67
                else:
                    row[s_col] = 100.0 + 0.08 * cyc + float(rng.normal(0.0, 0.1)) + idx * 0.2
            rows.append(row)
    return pd.DataFrame(rows)[ALL_COLS]


@pytest.mark.parametrize("sequence_mode", ["seq_raw", "seq_baselined"])
def test_causal_sequences_have_zero_future_or_cross_engine_leakage(sequence_mode: str) -> None:
    df = _make_synthetic_cmapss(n_engines=4, cycles_per_engine=45)
    train_df = df[df["unit_id"] <= 2].copy()
    val_df = df[df["unit_id"] > 2].copy()

    prep = FoldSequencePreprocessor(sequence_mode=sequence_mode, seq_len=15, init_baseline_cycles=10)
    prep.fit(train_df)
    assert "s1" in prep.dropped_sensors_ and "s5" in prep.dropped_sensors_

    x_orig, len_orig = prep.transform(val_df)

    # Corrupt all cycles > 25 AND corrupt engine 4 completely.
    val_pert = val_df.copy()
    val_pert.loc[val_pert["cycle"] > 25, SENSOR_COLS] = 99999.0
    val_pert.loc[val_pert["unit_id"] == 4, SENSOR_COLS] = -55555.0
    x_pert, len_pert = prep.transform(val_pert)

    engine3_past = (val_df["unit_id"] == 3) & (val_df["cycle"] <= 25)
    assert np.array_equal(len_orig[engine3_past.to_numpy()], len_pert[engine3_past.to_numpy()])
    assert np.allclose(
        x_orig[engine3_past.to_numpy()],
        x_pert[engine3_past.to_numpy()],
        atol=0.0,
        rtol=0.0,
    )

    # Sequence lengths at cycle 1..15 match cycle count; cycle > 15 caps at seq_len=15.
    u3_mask = (val_df["unit_id"] == 3).to_numpy()
    u3_lens = len_orig[u3_mask]
    assert int(u3_lens[0]) == 1
    assert int(u3_lens[9]) == 10
    assert np.all(u3_lens[14:] == 15)


def test_sequence_preprocessor_single_engine_invariance() -> None:
    df = _make_synthetic_cmapss(n_engines=5, cycles_per_engine=40)
    train_df = df[df["unit_id"] <= 3].copy()
    val_df = df[df["unit_id"] > 3].copy()

    prep = FoldSequencePreprocessor(sequence_mode="seq_baselined", seq_len=15)
    prep.fit(train_df)

    x_both, len_both = prep.transform(val_df)
    u4_only = val_df[val_df["unit_id"] == 4].copy()
    x_single, len_single = prep.transform(u4_only)

    u4_pos = np.where(val_df["unit_id"].to_numpy() == 4)[0]
    assert np.array_equal(len_both[u4_pos], len_single)
    assert np.allclose(x_both[u4_pos], x_single, atol=1e-6)


def test_lstm_inner_early_stopping_disjoint_and_deterministic() -> None:
    df = _make_synthetic_cmapss(n_engines=10, cycles_per_engine=40)
    train_df = df[df["unit_id"] <= 8].copy()
    val_df = df[df["unit_id"] > 8].copy()
    y_train = add_training_rul(train_df, cap=125)["rul"].to_numpy(dtype=np.float64)

    fit_u, es_u = split_inner_train_es_units(train_df["unit_id"].to_numpy(), val_fraction=0.25, seed=42)
    assert_engine_disjoint(fit_u, es_u)
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())

    preds = []
    for _ in range(2):
        reg = LSTMSequenceRegressor(
            sequence_mode="seq_baselined",
            seq_len=15,
            hidden_size=16,
            num_layers=2,
            dropout=0.1,
            batch_size=64,
            max_epochs=3,
            patience=3,
            seed=42,
        )
        reg.fit(train_df, y_train)
        assert_engine_disjoint(reg.inner_fit_units_, reg.inner_es_units_)
        assert_engine_disjoint(reg.inner_es_units_, val_df["unit_id"].unique())
        p = reg.predict(val_df)
        assert p.shape == (len(val_df),)
        assert np.isfinite(p).all()
        preds.append(p)

    assert np.allclose(preds[0], preds[1], atol=1e-6)
