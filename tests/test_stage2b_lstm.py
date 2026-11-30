"""Stage 2B automated tests: leakage, regime normalization, cross-dataset disjointness."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from turboguard.config import SENSOR_COLS
from turboguard.data.ingest import load_subset
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.features.preprocessing import FoldPreprocessor
from turboguard.features.sequences import FoldSequencePreprocessor
from turboguard.pipelines.stage1_fd001 import _subset_by_units
from turboguard.pipelines.stage2b_lstm import _build_lstm, _make_figures

CFG_FD002 = yaml.safe_load(open("configs/stage2b_fd002_lstm.yaml", encoding="utf-8"))
CFG_FD003 = yaml.safe_load(open("configs/stage2b_fd003_lstm.yaml", encoding="utf-8"))
CFG_FD004 = yaml.safe_load(open("configs/stage2b_fd004_lstm.yaml", encoding="utf-8"))

RAW_DIR = "data/raw"


def _load_holdout(cfg: dict) -> tuple:
    subset = cfg["experiment"]["subset"]
    df, _, _ = load_subset(subset, raw_dir=RAW_DIR)
    sp = json.loads(open(cfg["experiment"]["split_manifest"], encoding="utf-8").read())
    tr = _subset_by_units(df, sp["holdout"]["train_units"])
    va = _subset_by_units(df, sp["holdout"]["val_units"])
    return df, tr, va, sp


# ---------------------------------------------------------------------------
# T1: Engine-disjoint split integrity for all 3 Stage 2B datasets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", [CFG_FD002, CFG_FD003, CFG_FD004])
def test_holdout_splits_are_engine_disjoint(cfg):
    """Train and validation engine sets must have zero overlap across holdout and all CV folds."""
    df, tr, va, sp = _load_holdout(cfg)
    assert_engine_disjoint(tr["unit_id"].unique(), va["unit_id"].unique())
    subset = cfg["experiment"]["subset"]
    for fold_name, fold_spec in sp["cv_folds"].items():
        fold_tr_units = np.array(fold_spec["train_units"])
        fold_va_units = np.array(fold_spec["val_units"])
        assert_engine_disjoint(fold_tr_units, fold_va_units), f"{subset} {fold_name} has overlap"
    assert len(df["unit_id"].unique()) > 0


# ---------------------------------------------------------------------------
# T2: Strict causality — no future-cycle or cross-engine bleed (with & without regime norm)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_mode,use_regime_norm,subset", [
    ("seq_raw", False, "FD003"),
    ("seq_baselined", False, "FD003"),
    ("seq_raw", True, "FD002"),
    ("seq_baselined", True, "FD002"),
])
def test_causal_sequences_no_future_or_cross_engine_leakage(seq_mode, use_regime_norm, subset):
    """Corrupting future cycles (>25) or other engines must not alter past sequences (cycles <=25)."""
    df, _, _ = load_subset(subset, raw_dir=RAW_DIR)
    uids = sorted(df["unit_id"].unique())
    tr_df = df[df["unit_id"].isin(uids[:6])].copy()
    va_df = df[df["unit_id"].isin(uids[6:9])].copy().reset_index(drop=True)
    target_uid = uids[6]

    prep = FoldSequencePreprocessor(
        sequence_mode=seq_mode,
        seq_len=15,
        init_baseline_cycles=10,
        use_regime_normalization=use_regime_norm,
        n_regimes=6,
        seed=42,
    )
    prep.fit(tr_df)

    x_orig, len_orig = prep.transform(va_df)
    assert x_orig.shape[0] == len(va_df)
    assert (len_orig >= 1).all() and (len_orig <= 15).all()

    va_pert = va_df.copy()
    va_pert.loc[va_pert["cycle"] > 25, SENSOR_COLS] = 99999.0
    va_pert.loc[va_pert["unit_id"] != target_uid, SENSOR_COLS] = -55555.0
    x_pert, len_pert = prep.transform(va_pert)

    past_mask = ((va_df["unit_id"] == target_uid) & (va_df["cycle"] <= 25)).to_numpy()
    assert np.array_equal(len_orig[past_mask], len_pert[past_mask])
    assert np.allclose(x_orig[past_mask], x_pert[past_mask], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# T3: Regime normalization is train-only & drops regime-only sensors (FD002 & FD004)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", [CFG_FD002, CFG_FD004])
def test_regime_normalization_is_train_only(cfg):
    """FoldSequencePreprocessor & FoldPreprocessor fit regime stats strictly on train_df."""
    _, tr, va, _ = _load_holdout(cfg)

    prep = FoldSequencePreprocessor(
        sequence_mode="seq_baselined",
        seq_len=10,
        use_regime_normalization=True,
        n_regimes=6,
        seed=42,
    )
    prep.fit(tr)
    assert prep.tabular_prep_ is not None
    assert prep.tabular_prep_.regime_kmeans_ is not None
    assert prep.tabular_prep_.setting_scaler_ is not None
    # Verify regime-only sensors s1, s5, s18, s19 are dropped on FD002/FD004
    for s_const in ("s1", "s5", "s18", "s19"):
        assert s_const in prep.dropped_sensors_

    # Transforming single engine in val gives identical result to transforming full val (frozen centroids)
    u_first = int(va["unit_id"].iloc[0])
    x_val, _ = prep.transform(va)
    x_single, _ = prep.transform(va[va["unit_id"] == u_first].copy())
    pos = np.where(va["unit_id"].to_numpy() == u_first)[0]
    assert np.allclose(x_val[pos], x_single, atol=1e-6)

    # Same contract holds for tabular causal_temporal mode used by XGBoost/LightGBM
    tab_prep = FoldPreprocessor(feature_mode="causal_temporal", use_regime_normalization=True, n_regimes=6, seed=42)
    tab_prep.fit(tr)
    for s_const in ("s1", "s5", "s18", "s19"):
        assert s_const in tab_prep.dropped_sensors_
    x_tab = tab_prep.transform(va)
    assert len(x_tab) == len(va) and np.isfinite(x_tab.to_numpy()).all()


# ---------------------------------------------------------------------------
# T4: Inner early stopping engines disjoint from outer val — FD002, FD003, FD004
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("subset,cfg", [("FD002", CFG_FD002), ("FD003", CFG_FD003), ("FD004", CFG_FD004)])
def test_inner_es_disjoint_from_outer_val(subset, cfg):
    """LSTM inner early-stopping engines must not appear in the outer validation fold."""
    df, _, _ = load_subset(subset, raw_dir=RAW_DIR)
    sp = json.loads(open(cfg["experiment"]["split_manifest"], encoding="utf-8").read())
    fold_spec = sp["cv_folds"]["fold_0"]
    tr = _subset_by_units(df, fold_spec["train_units"])
    va = _subset_by_units(df, fold_spec["val_units"])

    reg = _build_lstm("seq_baselined", 42, cfg)
    reg.max_epochs = 2
    reg.patience = 2
    y_tr = add_training_rul(tr, cap=125)["rul"].to_numpy()
    reg.fit(tr, y_tr)

    assert_engine_disjoint(reg.inner_fit_units_, va["unit_id"].unique())
    assert_engine_disjoint(reg.inner_es_units_, va["unit_id"].unique())


def test_make_figures_renders_expected_files(tmp_path):
    """Ensure Stage 2B plotting logic succeeds with comparison_df columns."""
    import pandas as pd

    comp_df = pd.DataFrame([
        {
            "eval_source": "stage2b_lstm_oof", "slice": "per_engine_truncated_10", "rul_cap": "cap_125",
            "model": "lstm", "feature_mode": "seq_baselined",
            "mae_mean": 9.0, "mae_std": 0.5, "rmse_mean": 12.0, "rmse_std": 0.6, "r2_mean": 0.9,
            "nasa_score_mean_mean": 2.5, "nasa_score_mean_std": 0.3, "nasa_score_total_mean": 25.0,
            "mean_bias_mean": 0.1, "late_prediction_rate_mean": 0.5,
        },
        {
            "eval_source": "stage2b_lstm_cv5", "slice": "rul_le_145", "rul_cap": "cap_125",
            "model": "lstm", "feature_mode": "seq_baselined",
            "mae_mean": 8.5, "mae_std": 0.4, "rmse_mean": 11.5, "rmse_std": 0.5, "r2_mean": 0.91,
            "nasa_score_mean_mean": 2.3, "nasa_score_mean_std": 0.2, "nasa_score_total_mean": 230.0,
            "mean_bias_mean": -0.1, "late_prediction_rate_mean": 0.48,
        },
    ])
    bucket_df = pd.DataFrame([
        {"config": "lstm (seq_baselined, cap_125)", "rul_bucket": "0-30 (Critical)", "rmse": 4.5},
        {"config": "lstm (seq_baselined, cap_125)", "rul_bucket": "31-60 (Late)", "rmse": 6.5},
    ])
    figs = _make_figures("FDTEST", comp_df, bucket_df, 10, tmp_path)
    assert len(figs) == 3
    assert all(p.exists() and p.stat().st_size > 0 for p in figs)

