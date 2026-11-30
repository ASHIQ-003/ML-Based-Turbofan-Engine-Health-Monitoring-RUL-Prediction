"""Tests enforcing causal feature engineering, zero leakage, and Stage 1 models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from turboguard.config import ALL_COLS, SENSOR_COLS
from turboguard.data.rul import add_training_rul
from turboguard.features.causal import build_feature_matrix
from turboguard.features.preprocessing import FoldPreprocessor
from turboguard.models.registry import build_model
from turboguard.pipelines.stage1_fd001 import (
    _evaluate_slices,
    select_terminal_cycle_indices,
    select_truncated_engine_indices,
)


def _make_synthetic_cmapss(n_engines: int = 8, cycles_per_engine: int = 60, multi_regime: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for uid in range(1, n_engines + 1):
        for cyc in range(1, cycles_per_engine + 1):
            reg = cyc % 3 if multi_regime else 0
            s1_set = float(reg * 10)
            row = {
                "unit_id": uid,
                "cycle": cyc,
                "setting_1": s1_set + float(rng.normal(0, 0.001)),
                "setting_2": float(reg * 0.25),
                "setting_3": 100.0 if reg != 2 else 60.0,
            }
            for idx, s_col in enumerate(SENSOR_COLS):
                if s_col in {"s1", "s5"}:
                    # Pure regime-only / constant sensor
                    row[s_col] = 500.0 + reg * 25.0
                else:
                    row[s_col] = 100.0 + reg * 10.0 + 0.05 * cyc + float(rng.normal(0, 0.1)) + idx * 0.1
            rows.append(row)
    return pd.DataFrame(rows)[ALL_COLS]


def test_causal_features_have_zero_future_leakage() -> None:
    df = _make_synthetic_cmapss(n_engines=2, cycles_per_engine=60)
    active = ["s2", "s3", "s4", "s11"]

    df_perturbed = df.copy()
    # Corrupt ALL future observations (cycle > 30) on both engines.
    future_mask = df_perturbed["cycle"] > 30
    df_perturbed.loc[future_mask, active] = 99999.0

    feat_orig = build_feature_matrix(df, sensor_cols=active, feature_mode="causal_temporal")
    feat_pert = build_feature_matrix(df_perturbed, sensor_cols=active, feature_mode="causal_temporal")

    past_mask = df["cycle"] <= 30
    assert np.allclose(
        feat_orig.loc[past_mask].to_numpy(),
        feat_pert.loc[past_mask].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )


def test_fold_preprocessor_never_leaks_validation_stats() -> None:
    train_df = _make_synthetic_cmapss(n_engines=6, cycles_per_engine=40)
    val_df = _make_synthetic_cmapss(n_engines=2, cycles_per_engine=40)
    val_df["unit_id"] = val_df["unit_id"] + 100

    prep = FoldPreprocessor(feature_mode="causal_temporal", use_regime_normalization=False)
    prep.fit(train_df)
    assert "s1" in prep.dropped_sensors_ and "s5" in prep.dropped_sensors_

    x_val_full = prep.transform(val_df)
    # Transforming engine 101 alone must yield identical features to transforming both engines together.
    val_single = val_df[val_df["unit_id"] == 101].copy()
    x_val_single = prep.transform(val_single)
    assert np.allclose(
        x_val_full.loc[val_single.index].to_numpy(),
        x_val_single.to_numpy(),
        atol=1e-12,
    )


def test_regime_aware_preprocessor_drops_regime_only_sensors() -> None:
    df = _make_synthetic_cmapss(n_engines=8, cycles_per_engine=45, multi_regime=True)
    train_df = df[df["unit_id"] <= 6].copy()
    val_df = df[df["unit_id"] > 6].copy()

    prep = FoldPreprocessor(
        feature_mode="snapshot",
        use_regime_normalization=True,
        n_regimes=3,
        seed=42,
    )
    x_tr = prep.fit_transform(train_df)
    x_va = prep.transform(val_df)
    # s1 and s5 vary across regimes in raw units, yet have zero within-regime variance -> must be dropped!
    assert "s1" in prep.dropped_sensors_
    assert "s5" in prep.dropped_sensors_
    assert list(x_tr.columns) == list(x_va.columns)
    assert np.isfinite(x_va.to_numpy()).all()


def test_all_stage1_models_fit_and_predict_smoke() -> None:
    cfg = yaml.safe_load(open("configs/stage1_fd001.yaml", encoding="utf-8"))
    df = _make_synthetic_cmapss(n_engines=6, cycles_per_engine=40)
    train_df = df[df["unit_id"] <= 4].copy()
    val_df = df[df["unit_id"] > 4].copy()

    prep = FoldPreprocessor(feature_mode="causal_temporal", use_regime_normalization=False)
    x_tr = prep.fit_transform(train_df)
    x_va = prep.transform(val_df)
    y_tr = add_training_rul(train_df, cap=125)["rul"].to_numpy()

    for model_name, spec in cfg["models"].items():
        # Keep RF/boosting small for sub-second unit test smoke check.
        fast_spec = {"type": spec["type"], "params": dict(spec.get("params", {}))}
        if "n_estimators" in fast_spec["params"]:
            fast_spec["params"]["n_estimators"] = 10
        model = build_model(model_name, fast_spec, seed=42)
        model.fit(x_tr, y_tr)
        preds = model.predict(x_va)
        assert preds.shape == (len(val_df),)
        assert np.isfinite(preds).all()


def test_per_engine_truncation_and_high_rul_slices() -> None:
    df = _make_synthetic_cmapss(n_engines=5, cycles_per_engine=170)
    y_true = add_training_rul(df, cap=None)["rul"].to_numpy(dtype=np.float64)

    trunc_idx_a = select_truncated_engine_indices(df, y_true, min_cycle=31, min_rul=7, max_rul=145, seed=42)
    trunc_idx_b = select_truncated_engine_indices(df, y_true, min_cycle=31, min_rul=7, max_rul=145, seed=42)
    assert np.array_equal(trunc_idx_a, trunc_idx_b)
    assert len(trunc_idx_a) == 5
    assert df.iloc[trunc_idx_a]["unit_id"].nunique() == 5
    assert (df.iloc[trunc_idx_a]["cycle"] >= 31).all()
    assert ((y_true[trunc_idx_a] >= 7) & (y_true[trunc_idx_a] <= 145)).all()

    term_idx = select_terminal_cycle_indices(df)
    assert len(term_idx) == 5
    assert np.all(y_true[term_idx] == 0.0)

    slices = _evaluate_slices(df, y_true, y_true.copy(), early_denom=13.0, late_denom=10.0)
    for key in ["all_rows", "rul_le_125", "rul_gt_125", "rul_le_145", "rul_le_50", "per_engine_truncated", "per_engine_terminal_t_max"]:
        assert key in slices
    assert slices["per_engine_truncated"]["n_samples"] == 5
    assert slices["per_engine_terminal_t_max"]["n_samples"] == 5
