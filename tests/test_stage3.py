"""Automated Stage 3 tests: checkpoint truncation, 3-way isolation, conformal UQ, and freeze reload."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turboguard.config import SENSOR_COLS, SETTING_COLS
from turboguard.data.splits import assert_engine_disjoint
from turboguard.evaluation.checkpoints import (
    run_checkpoint_inference,
    truncate_at_fixed_cycle,
    truncate_at_life_fraction,
)
from turboguard.evaluation.uncertainty import (
    SplitConformalCalibrator,
    evaluate_intervals,
    finite_sample_conformal_quantile,
)
from turboguard.features.sequences import FoldSequencePreprocessor
from turboguard.models.lstm import LSTMSequenceRegressor
from turboguard.pipelines.stage3_prepare import (
    build_three_way_engine_split,
    load_frozen_lstm,
    save_frozen_lstm,
)


def _make_synthetic_cmapss(n_engines: int = 20, min_len: int = 80, max_len: int = 150, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for uid in range(1, n_engines + 1):
        t_max = int(rng.integers(min_len, max_len + 1))
        for cyc in range(1, t_max + 1):
            row: dict[str, float | int] = {"unit_id": uid, "cycle": cyc}
            for sc in SETTING_COLS:
                row[sc] = float(rng.normal(0.0, 1.0))
            for idx, s in enumerate(SENSOR_COLS):
                row[s] = float(100.0 + idx + 0.05 * cyc + rng.normal(0.0, 0.2))
            rows.append(row)
    return pd.DataFrame(rows)


def test_three_way_split_disjoint_and_sufficient_for_95_conformal() -> None:
    for n_total in (100, 249, 260):
        units = np.arange(1, n_total + 1)
        sp = build_three_way_engine_split(units, fit_fraction=0.60, cal_fraction=0.20, seed=42)
        assert_engine_disjoint(sp["fit_units"], sp["cal_units"])
        assert_engine_disjoint(sp["fit_units"], sp["val_units"])
        assert_engine_disjoint(sp["cal_units"], sp["val_units"])
        assert len(sp["fit_units"]) + len(sp["cal_units"]) + len(sp["val_units"]) == n_total
        assert len(sp["cal_units"]) >= 19  # required for finite 95% split-conformal quantile


def test_checkpoint_truncation_prevents_future_leakage() -> None:
    df = _make_synthetic_cmapss(n_engines=8, min_len=90, max_len=140, seed=7)
    prep = FoldSequencePreprocessor(sequence_mode="seq_baselined", seq_len=15, use_regime_normalization=True, n_regimes=3)
    prep.fit(df)

    # Corrupt all rows strictly after 50% of each engine's T_max
    df_corrupt = df.copy()
    tmax = df_corrupt.groupby("unit_id")["cycle"].transform("max")
    ckpt_50 = np.maximum(1, np.floor(0.50 * tmax).astype(np.int64))
    future_mask = df_corrupt["cycle"] > ckpt_50
    for s in SENSOR_COLS:
        df_corrupt.loc[future_mask, s] += 1e5

    res_clean = run_checkpoint_inference(
        df, lambda d: prep.transform(d)[0][:, -1, 0], life_fractions=[0.50], fixed_cycles=[30], rul_cap=125
    )
    res_corrupt = run_checkpoint_inference(
        df_corrupt, lambda d: prep.transform(d)[0][:, -1, 0], life_fractions=[0.50], fixed_cycles=[30], rul_cap=125
    )
    np.testing.assert_allclose(res_clean[0]["y_pred"], res_corrupt[0]["y_pred"], atol=1e-6)
    np.testing.assert_allclose(res_clean[0]["y_capped"], res_corrupt[0]["y_capped"])

    trunc_fixed, ckpt_rows, y_cap, y_uncap = truncate_at_fixed_cycle(df, 30, rul_cap=125)
    assert (trunc_fixed["cycle"] <= 30).all()
    assert len(ckpt_rows) == 8
    assert (y_cap <= 125.0).all()
    assert (y_uncap >= y_cap).all()


def test_finite_sample_conformal_quantile_and_calibrator() -> None:
    # n=18 is insufficient for 95% (ceil(19*0.95)=19 > 18) -> inf
    assert np.isinf(finite_sample_conformal_quantile(np.arange(1.0, 19.0), alpha=0.05))
    # n=19 is sufficient (ceil(20*0.95)=19) -> max element 19.0
    assert finite_sample_conformal_quantile(np.arange(1.0, 20.0), alpha=0.05) == pytest.approx(19.0)

    rng = np.random.default_rng(123)
    y_cal = rng.uniform(10.0, 125.0, size=200)
    sigma_cal = rng.uniform(1.0, 5.0, size=200)
    y_pred_cal = y_cal + rng.normal(0.0, sigma_cal)

    cal_norm = SplitConformalCalibrator(confidence_levels=(0.90, 0.95), normalized=True, scale_floor=1.0)
    cal_norm.fit(y_cal, y_pred_cal, scale=sigma_cal)

    y_test = rng.uniform(10.0, 125.0, size=500)
    sigma_test = rng.uniform(1.0, 5.0, size=500)
    y_pred_test = y_test + rng.normal(0.0, sigma_test)
    lo, hi = cal_norm.predict_interval(y_pred_test, confidence=0.95, scale=sigma_test, clip_lower_zero=True)
    assert np.all(lo >= 0.0)
    assert np.all(hi >= lo)
    iv = evaluate_intervals(y_test, lo, hi)
    assert iv["picp"] >= 0.91  # finite-sample ~95% coverage

    reloaded = SplitConformalCalibrator.from_dict(cal_norm.to_dict())
    lo2, hi2 = reloaded.predict_interval(y_pred_test, confidence=0.95, scale=sigma_test, clip_lower_zero=True)
    np.testing.assert_allclose(lo, lo2)
    np.testing.assert_allclose(hi, hi2)


def test_frozen_lstm_save_and_deterministic_reload(tmp_path: Path) -> None:
    df = _make_synthetic_cmapss(n_engines=12, min_len=50, max_len=70, seed=99)
    fit_df = df[df["unit_id"] <= 8].copy()
    val_df = df[df["unit_id"] > 8].copy()
    y_fit = np.clip(fit_df.groupby("unit_id")["cycle"].transform("max").to_numpy() - fit_df["cycle"].to_numpy(), 0, 125).astype(np.float64)

    reg = LSTMSequenceRegressor(
        sequence_mode="seq_baselined",
        seq_len=10,
        hidden_size=16,
        num_layers=1,
        max_epochs=2,
        patience=2,
        batch_size=64,
        seed=42,
    )
    reg.fit(fit_df, y_fit)
    preds_orig = reg.predict(val_df)

    save_frozen_lstm(reg, tmp_path, seed=42)
    reloaded = load_frozen_lstm(tmp_path, seed=42)
    preds_reloaded = reloaded.predict(val_df)
    np.testing.assert_allclose(preds_orig, preds_reloaded, atol=1e-6)


def test_stage3_prepare_never_references_official_test_labels() -> None:
    import ast

    src = Path("src/turboguard/pipelines/stage3_prepare.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mod_doc = ast.get_docstring(tree, clean=False) or ""
    assert "load_subset(" not in src
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == mod_doc:
                continue
            assert "RUL_" not in node.value
            assert "test_" not in node.value
