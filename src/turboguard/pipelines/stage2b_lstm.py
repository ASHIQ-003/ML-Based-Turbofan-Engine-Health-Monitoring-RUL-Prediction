"""Stage 2B — Cross-dataset LSTM & Stage 1 tree benchmark for FD002, FD003, FD004.

Identical evaluation protocol, architecture, and anti-leakage controls to Stage 2A.
Key additions vs Stage 2A:
- Multi-regime sensor normalization (KMeans + per-regime stats, train-only) for FD002/FD004.
- Comparable Stage 1 XGBoost & LightGBM benchmarks on FD002/FD003/FD004.
- Regime-normalization ablation (H3) on FD002/FD004 holdout.
Stage 1 (experiments/stage1/) and Stage 2A (experiments/stage2a/) artifacts are never modified.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from turboguard.data.ingest import load_subset, verify_raw_manifest
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.evaluation.metrics import evaluate_predictions
from turboguard.features.preprocessing import FoldPreprocessor
from turboguard.models.lstm import LSTMSequenceRegressor
from turboguard.pipelines.stage1_fd001 import (
    _compute_lifecycle_error_breakdown,
    _evaluate_slices,
    _fit_and_eval_prepared,
    _flatten_records,
    _subset_by_units,
    select_terminal_cycle_indices,
    select_truncated_engine_indices,
)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})

REGISTRY_SLICES = ["all_rows", "rul_le_125", "rul_gt_125", "rul_le_145", "per_engine_truncated"]


def _build_lstm(
    sequence_mode: str,
    seed: int,
    cfg: dict[str, Any],
    use_regime_override: bool | None = None,
) -> LSTMSequenceRegressor:
    feat_cfg = cfg["features"]
    m_cfg = cfg["model"]
    use_regime = bool(feat_cfg["use_regime_normalization"]) if use_regime_override is None else use_regime_override
    return LSTMSequenceRegressor(
        sequence_mode=sequence_mode,
        seq_len=int(feat_cfg["sequence_length"]),
        init_baseline_cycles=int(feat_cfg["init_baseline_cycles"]),
        include_cycle=bool(feat_cfg["include_cycle"]),
        std_threshold=float(feat_cfg["std_threshold"]),
        use_regime_normalization=use_regime,
        n_regimes=int(feat_cfg.get("n_regimes", 6)),
        scale_features=bool(feat_cfg["scale_features"]),
        hidden_size=int(m_cfg["hidden_size"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
        learning_rate=float(m_cfg["learning_rate"]),
        weight_decay=float(m_cfg["weight_decay"]),
        batch_size=int(m_cfg["batch_size"]),
        max_epochs=int(m_cfg["max_epochs"]),
        patience=int(m_cfg["patience"]),
        early_stop_val_fraction=float(m_cfg["early_stop_val_fraction"]),
        grad_clip_norm=float(m_cfg["grad_clip_norm"]),
        seed=seed,
    )


def _fit_and_eval_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    sequence_mode: str,
    rul_cap: int | None,
    seed: int,
    cfg: dict[str, Any],
    use_regime_override: bool | None = None,
) -> tuple[dict[str, Any], np.ndarray, LSTMSequenceRegressor]:
    """Fit an LSTM strictly inside `train_df`; evaluate against uncapped `val_df` truth."""
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())
    y_train = add_training_rul(train_df, cap=rul_cap)["rul"].to_numpy(dtype=np.float64)
    y_val_uncapped = add_training_rul(val_df, cap=None)["rul"].to_numpy(dtype=np.float64)

    reg = _build_lstm(sequence_mode=sequence_mode, seed=seed, cfg=cfg, use_regime_override=use_regime_override)
    t0 = time.perf_counter()
    reg.fit(train_df, y_train)
    train_seconds = time.perf_counter() - t0

    assert_engine_disjoint(reg.inner_fit_units_, val_df["unit_id"].unique())
    assert_engine_disjoint(reg.inner_es_units_, val_df["unit_id"].unique())

    y_pred = np.clip(reg.predict(val_df), a_min=0.0, a_max=None)
    eval_cfg = cfg["evaluation"]
    tgt_cfg = cfg["targets"]
    slice_metrics = _evaluate_slices(
        val_df,
        y_val_uncapped,
        y_pred,
        early_denom=float(eval_cfg["early_denom"]),
        late_denom=float(eval_cfg["late_denom"]),
        test_range_threshold=int(tgt_cfg["test_range_rul_threshold"]),
        truncation_seed=int(cfg["experiment"]["seeds"][0]),
    )
    assert reg.seq_prep_ is not None
    record: dict[str, Any] = {
        "feature_mode": sequence_mode,
        "rul_cap": "uncapped" if rul_cap is None else f"cap_{rul_cap}",
        "model": cfg["model"]["name"],
        "seed": seed,
        "n_features": len(reg.seq_prep_.feature_names_),
        "dropped_sensors": ",".join(reg.seq_prep_.dropped_sensors_),
        "train_seconds": float(train_seconds),
        "metrics_by_slice": slice_metrics,
        "diagnostics": dict(reg.diagnostics_),
    }
    return record, y_pred, reg


def _aggregate_holdout(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["feature_mode", "rul_cap", "model", "slice"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            n_features=("n_features", "first"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            nasa_score_mean_mean=("nasa_score_mean", "mean"),
            nasa_score_total_mean=("nasa_score_total", "mean"),
            mean_bias_mean=("mean_bias", "mean"),
            late_prediction_rate_mean=("late_prediction_rate", "mean"),
            train_seconds_mean=("train_seconds", "mean"),
        )
        .sort_values(["slice", "rul_cap", "rmse_mean"])
        .reset_index(drop=True)
    )


def _aggregate_cv(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["feature_mode", "rul_cap", "model", "slice"], as_index=False)
        .agg(
            n_samples_mean=("n_samples", "mean"),
            n_features=("n_features", "first"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            nasa_score_mean_mean=("nasa_score_mean", "mean"),
            nasa_score_mean_std=("nasa_score_mean", "std"),
            nasa_score_total_mean=("nasa_score_total", "mean"),
            nasa_score_total_std=("nasa_score_total", "std"),
            mean_bias_mean=("mean_bias", "mean"),
            late_prediction_rate_mean=("late_prediction_rate", "mean"),
            train_seconds_mean=("train_seconds", "mean"),
        )
        .sort_values(["slice", "rul_cap", "rmse_mean"])
        .reset_index(drop=True)
    )


def _evaluate_oof_pool(
    oof_preds: dict[tuple[str, str, str], list[pd.DataFrame]],
    truncation_seeds: list[int],
    early_denom: float,
    late_denom: float,
    max_rul_test: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate pooled out-of-fold predictions across per-engine truncated draws and terminal cycle."""
    oof_rows: list[dict[str, Any]] = []
    for (feature_mode, cap_label, model_name), parts in oof_preds.items():
        oof_df = pd.concat(parts, ignore_index=True).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        n_engines = int(oof_df["unit_id"].nunique())
        y_t = oof_df["y_true"].to_numpy()
        y_p = oof_df["y_pred"].to_numpy()

        for tseed in truncation_seeds:
            t_idx = select_truncated_engine_indices(oof_df, y_t, min_rul=7, max_rul=max_rul_test, seed=tseed)
            m = evaluate_predictions(y_t[t_idx], y_p[t_idx], early_denom=early_denom, late_denom=late_denom)
            oof_rows.append(
                {
                    "eval_unit": f"per_engine_truncated_{n_engines}",
                    "trunc_seed": tseed,
                    "feature_mode": feature_mode,
                    "rul_cap": cap_label,
                    "model": model_name,
                    **m,
                }
            )

        term_idx = select_terminal_cycle_indices(oof_df)
        m_term = evaluate_predictions(y_t[term_idx], y_p[term_idx], early_denom=early_denom, late_denom=late_denom)
        oof_rows.append(
            {
                "eval_unit": f"per_engine_terminal_t_max_{n_engines}",
                "trunc_seed": 0,
                "feature_mode": feature_mode,
                "rul_cap": cap_label,
                "model": model_name,
                **m_term,
            }
        )

    draws_df = pd.DataFrame(oof_rows)
    summary_df = (
        draws_df.groupby(["eval_unit", "feature_mode", "rul_cap", "model"], as_index=False)
        .agg(
            n_engines=("n_samples", "first"),
            n_draws=("trunc_seed", "count"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            nasa_score_mean_mean=("nasa_score_mean", "mean"),
            nasa_score_mean_std=("nasa_score_mean", "std"),
            nasa_score_total_mean=("nasa_score_total", "mean"),
            nasa_score_total_std=("nasa_score_total", "std"),
            mean_bias_mean=("mean_bias", "mean"),
            late_prediction_rate_mean=("late_prediction_rate", "mean"),
        )
        .sort_values(["eval_unit", "rul_cap", "rmse_mean"])
        .reset_index(drop=True)
    )
    return draws_df, summary_df


def _prepare_tabular_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_mode: str,
    cfg: dict[str, Any],
    stage1_cfg: dict[str, Any],
    seed: int,
    use_regime_override: bool | None = None,
) -> tuple[FoldPreprocessor, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Prepare tabular features cleanly with subset-appropriate regime normalization."""
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())
    feat_cfg = cfg["features"]
    s1_feat = stage1_cfg["features"]
    use_regime = bool(feat_cfg["use_regime_normalization"]) if use_regime_override is None else use_regime_override

    prep = FoldPreprocessor(
        feature_mode=feature_mode,
        rolling_windows=tuple(int(w) for w in s1_feat["rolling_windows"]),
        init_baseline_cycles=int(feat_cfg["init_baseline_cycles"]),
        include_cycle=bool(feat_cfg["include_cycle"]),
        std_threshold=float(feat_cfg["std_threshold"]),
        use_regime_normalization=use_regime,
        n_regimes=int(feat_cfg.get("n_regimes", 6)),
        scale_features=bool(feat_cfg["scale_features"]),
        seed=seed,
    )
    x_tr = prep.fit_transform(train_df)
    x_va = prep.transform(val_df)
    y_tr_cap = add_training_rul(train_df, cap=125)["rul"].to_numpy(dtype=np.float64)
    y_va_uncap = add_training_rul(val_df, cap=None)["rul"].to_numpy(dtype=np.float64)
    return prep, x_tr, x_va, y_tr_cap, y_va_uncap


def _run_tabular_benchmark(
    subset: str,
    df: pd.DataFrame,
    sp: dict[str, Any],
    cfg: dict[str, Any],
    stage1_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Run frozen Stage 1 XGBoost & LightGBM (cap_125) on identical Stage 2B splits."""
    seeds: list[int] = [int(s) for s in cfg["experiment"]["seeds"]]
    seed0 = seeds[0]
    trunc_seeds: list[int] = [int(s) for s in cfg["evaluation"]["truncation_seeds"]]
    eval_cfg = cfg["evaluation"]
    max_rul_test = int(cfg["targets"]["test_range_rul_threshold"])
    tab_models = {k: stage1_cfg["models"][k] for k in ("xgboost", "lightgbm")}
    tab_modes = ["causal_temporal", "snapshot"]

    tr_df = _subset_by_units(df, sp["holdout"]["train_units"])
    va_df = _subset_by_units(df, sp["holdout"]["val_units"])
    holdout_records: list[dict[str, Any]] = []
    holdout_preds_seed0: dict[str, np.ndarray] = {}

    for fmode in tab_modes:
        prep, x_tr, x_va, y_tr_cap, y_va_uncap = _prepare_tabular_split(
            tr_df, va_df, fmode, cfg, stage1_cfg, seed=seed0
        )
        for seed in seeds:
            for m_name, m_spec in tab_models.items():
                print(f"[Stage 2B {subset} Tabular Holdout] mode={fmode} model={m_name} seed={seed}...", flush=True)
                rec, y_pred, _ = _fit_and_eval_prepared(
                    va_df, prep, x_tr, x_va, y_tr_cap, y_va_uncap,
                    feature_mode=fmode, rul_cap=125, model_name=m_name, model_spec=m_spec, seed=seed, cfg=cfg,
                )
                holdout_records.append(rec)
                if seed == seed0 and fmode == "causal_temporal":
                    holdout_preds_seed0[f"{m_name} (causal_temporal, cap_125)"] = y_pred

    tab_holdout_df = _flatten_records(holdout_records, split_tag="holdout")
    tab_holdout_agg = _aggregate_holdout(tab_holdout_df)

    cv_records: list[dict[str, Any]] = []
    oof_preds: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    for fold_name, fold_spec in sp["cv_folds"].items():
        f_tr = _subset_by_units(df, fold_spec["train_units"])
        f_va = _subset_by_units(df, fold_spec["val_units"])
        for fmode in tab_modes:
            prep, x_tr, x_va, y_tr_cap, y_va_uncap = _prepare_tabular_split(
                f_tr, f_va, fmode, cfg, stage1_cfg, seed=seed0
            )
            for m_name, m_spec in tab_models.items():
                print(f"[Stage 2B {subset} Tabular CV] {fold_name} mode={fmode} model={m_name}...", flush=True)
                rec, y_pred_cv, _ = _fit_and_eval_prepared(
                    f_va, prep, x_tr, x_va, y_tr_cap, y_va_uncap,
                    feature_mode=fmode, rul_cap=125, model_name=m_name, model_spec=m_spec, seed=seed0, cfg=cfg,
                )
                rec["fold"] = fold_name
                cv_records.append(rec)
                oof_preds.setdefault((fmode, "cap_125", m_name), []).append(
                    pd.DataFrame(
                        {
                            "unit_id": f_va["unit_id"].to_numpy(),
                            "cycle": f_va["cycle"].to_numpy(),
                            "y_true": y_va_uncap,
                            "y_pred": y_pred_cv,
                        }
                    )
                )

    tab_cv_df = _flatten_records(cv_records, split_tag="cv5")
    tab_cv_agg = _aggregate_cv(tab_cv_df)
    tab_oof_draws, tab_oof_agg = _evaluate_oof_pool(
        oof_preds, trunc_seeds, float(eval_cfg["early_denom"]), float(eval_cfg["late_denom"]), max_rul_test
    )
    return tab_holdout_df, tab_holdout_agg, tab_cv_df, tab_cv_agg, tab_oof_draws, tab_oof_agg, holdout_preds_seed0


def _run_regime_ablation(
    subset: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    cfg: dict[str, Any],
    stage1_cfg: dict[str, Any],
    lstm_holdout_df: pd.DataFrame,
    tab_holdout_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare use_regime_normalization=True (from holdout seed[0]) vs False (H3 ablation)."""
    seed0 = int(cfg["experiment"]["seeds"][0])
    rows: list[dict[str, Any]] = []
    threshold_slice = f"rul_le_{int(cfg['targets']['test_range_rul_threshold'])}"

    # Extract existing regime_norm=True rows for seed0, cap_125
    for seq_mode in cfg["features"]["sequence_modes"]:
        sub = lstm_holdout_df[
            (lstm_holdout_df["seed"] == seed0)
            & (lstm_holdout_df["feature_mode"] == seq_mode)
            & (lstm_holdout_df["rul_cap"] == "cap_125")
            & (lstm_holdout_df["slice"].isin([threshold_slice, "per_engine_truncated", "all_rows"]))
        ]
        for _, r in sub.iterrows():
            rows.append({
                "subset": subset, "model": "lstm", "feature_mode": seq_mode,
                "use_regime_normalization": True, "slice": r["slice"],
                "mae": r["mae"], "rmse": r["rmse"], "r2": r["r2"],
                "nasa_score_mean": r["nasa_score_mean"], "mean_bias": r["mean_bias"],
            })

    for m_name in ("xgboost", "lightgbm"):
        sub = tab_holdout_df[
            (tab_holdout_df["seed"] == seed0)
            & (tab_holdout_df["feature_mode"] == "causal_temporal")
            & (tab_holdout_df["model"] == m_name)
            & (tab_holdout_df["slice"].isin([threshold_slice, "per_engine_truncated", "all_rows"]))
        ]
        for _, r in sub.iterrows():
            rows.append({
                "subset": subset, "model": m_name, "feature_mode": "causal_temporal",
                "use_regime_normalization": True, "slice": r["slice"],
                "mae": r["mae"], "rmse": r["rmse"], "r2": r["r2"],
                "nasa_score_mean": r["nasa_score_mean"], "mean_bias": r["mean_bias"],
            })

    # Fit regime_norm=False equivalents on Holdout seed0, cap_125
    for seq_mode in cfg["features"]["sequence_modes"]:
        print(f"[Stage 2B {subset} H3 Ablation] lstm mode={seq_mode} regime_norm=False...", flush=True)
        rec, _, _ = _fit_and_eval_lstm(
            tr_df, va_df, seq_mode, 125, seed0, cfg, use_regime_override=False
        )
        for s_name in (threshold_slice, "per_engine_truncated", "all_rows"):
            if s_name in rec["metrics_by_slice"]:
                m = rec["metrics_by_slice"][s_name]
                rows.append({
                    "subset": subset, "model": "lstm", "feature_mode": seq_mode,
                    "use_regime_normalization": False, "slice": s_name,
                    "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"],
                    "nasa_score_mean": m["nasa_score_mean"], "mean_bias": m["mean_bias"],
                })

    prep, x_tr, x_va, y_tr_cap, y_va_uncap = _prepare_tabular_split(
        tr_df, va_df, "causal_temporal", cfg, stage1_cfg, seed=seed0, use_regime_override=False
    )
    for m_name in ("xgboost", "lightgbm"):
        print(f"[Stage 2B {subset} H3 Ablation] {m_name} mode=causal_temporal regime_norm=False...", flush=True)
        rec, _, _ = _fit_and_eval_prepared(
            va_df, prep, x_tr, x_va, y_tr_cap, y_va_uncap,
            feature_mode="causal_temporal", rul_cap=125, model_name=m_name,
            model_spec=stage1_cfg["models"][m_name], seed=seed0, cfg=cfg,
        )
        for s_name in (threshold_slice, "per_engine_truncated", "all_rows"):
            if s_name in rec["metrics_by_slice"]:
                m = rec["metrics_by_slice"][s_name]
                rows.append({
                    "subset": subset, "model": m_name, "feature_mode": "causal_temporal",
                    "use_regime_normalization": False, "slice": s_name,
                    "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"],
                    "nasa_score_mean": m["nasa_score_mean"], "mean_bias": m["mean_bias"],
                })

    return pd.DataFrame(rows).sort_values(["slice", "model", "feature_mode", "use_regime_normalization"]).reset_index(drop=True)


def _update_registry(subset: str, lstm_cv_agg: pd.DataFrame, tab_cv_agg: pd.DataFrame) -> None:
    """Append stage2b_cv5 rows idempotently while keeping stage1_cv5 and stage2a_cv5 untouched."""
    reg_path = Path("experiments/registry.csv")
    combined_cv = pd.concat([lstm_cv_agg, tab_cv_agg], ignore_index=True)
    reg_new = combined_cv[combined_cv["slice"].isin(REGISTRY_SLICES)].copy()
    reg_new.insert(0, "stage", "stage2b_cv5")
    reg_new.insert(1, "subset", subset)

    if reg_path.exists():
        reg_existing = pd.read_csv(reg_path)
        keep_mask = ~((reg_existing["stage"] == "stage2b_cv5") & (reg_existing["subset"] == subset))
        reg_existing = reg_existing[keep_mask]
        # Align column order cleanly with existing registry schema
        cols = list(reg_existing.columns)
        for c in cols:
            if c not in reg_new.columns:
                reg_new[c] = np.nan
        reg_new = reg_new[cols]
        reg_merged = pd.concat([reg_existing, reg_new], ignore_index=True)
    else:
        reg_merged = reg_new
    reg_merged.to_csv(reg_path, index=False)


def _finalize_subset_outputs(
    subset: str,
    cfg_path: str | Path,
    cfg: dict[str, Any],
    n_cv_engines: int,
    n_holdout_val: int,
    cv_summary: pd.DataFrame,
    oof_summary: pd.DataFrame,
    tab_cv_agg: pd.DataFrame,
    tab_oof_agg: pd.DataFrame,
    bucket_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    regime_ablation_records: list[dict[str, Any]],
    out_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    """Assemble comparison CSV, figures, registry entries, and summary JSON."""
    subset_lc = subset.lower()
    max_rul_test = int(cfg["targets"]["test_range_rul_threshold"])
    trunc_key = f"per_engine_truncated_{n_cv_engines}"
    cv_slices = ["rul_le_145", "rul_le_50", "rul_le_125", "rul_gt_125", "all_rows"]
    comp_cols = [
        "eval_source", "slice", "rul_cap", "model", "feature_mode",
        "mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean",
        "nasa_score_mean_mean", "nasa_score_mean_std", "nasa_score_total_mean",
        "mean_bias_mean", "late_prediction_rate_mean",
    ]
    lstm_cv_part = cv_summary[cv_summary["slice"].isin(cv_slices)].copy()
    lstm_cv_part["eval_source"] = "stage2b_lstm_cv5"
    tab_cv_part = tab_cv_agg[tab_cv_agg["slice"].isin(cv_slices)].copy()
    tab_cv_part["eval_source"] = "stage2b_tabular_cv5"
    lstm_oof_part = oof_summary[oof_summary["eval_unit"] == trunc_key].rename(columns={"eval_unit": "slice"}).copy()
    lstm_oof_part["eval_source"] = "stage2b_lstm_oof"
    tab_oof_part = tab_oof_agg[tab_oof_agg["eval_unit"] == trunc_key].rename(columns={"eval_unit": "slice"}).copy()
    tab_oof_part["eval_source"] = "stage2b_tabular_oof"
    comparison_df = (
        pd.concat(
            [lstm_cv_part[comp_cols], tab_cv_part[comp_cols], lstm_oof_part[comp_cols], tab_oof_part[comp_cols]],
            ignore_index=True,
        )
        .sort_values(["slice", "rul_cap", "rmse_mean"])
        .reset_index(drop=True)
    )
    comparison_df.to_csv(out_dir / f"{subset_lc}_stage2b_comparison.csv", index=False)

    figs = _make_figures(subset, comparison_df, bucket_df, n_cv_engines, fig_dir)
    _update_registry(subset, cv_summary, tab_cv_agg)

    oof_trunc = oof_summary[oof_summary["eval_unit"] == trunc_key]
    best_lstm_oof = oof_trunc.sort_values("rmse_mean").iloc[0].to_dict() if len(oof_trunc) > 0 else None
    all_oof_trunc = pd.concat([oof_summary, tab_oof_agg], ignore_index=True)
    all_oof_trunc = all_oof_trunc[all_oof_trunc["eval_unit"] == trunc_key]
    best_overall_oof = all_oof_trunc.sort_values("rmse_mean").iloc[0].to_dict() if len(all_oof_trunc) > 0 else None

    cv_key = f"rul_le_{max_rul_test}"
    cv_145 = cv_summary[cv_summary["slice"] == cv_key]
    best_lstm_cv = cv_145.sort_values("rmse_mean").iloc[0].to_dict() if len(cv_145) > 0 else None

    summary: dict[str, Any] = {
        "subset": subset,
        "config": str(cfg_path),
        "use_regime_normalization": bool(cfg["features"]["use_regime_normalization"]),
        "n_cv_engines": n_cv_engines,
        "n_holdout_val_engines": n_holdout_val,
        "best_lstm_oof_truncated": best_lstm_oof,
        "best_overall_oof_truncated": best_overall_oof,
        "best_lstm_cv_rul_le_145": best_lstm_cv,
        "lstm_oof_summary": oof_summary.to_dict(orient="records"),
        "tabular_oof_summary": tab_oof_agg.to_dict(orient="records"),
        "regime_ablation_holdout": regime_ablation_records,
        "training_diagnostics_mean": (
            diag_df.groupby(["split", "feature_mode", "rul_cap"], as_index=False)[
                ["epochs_run", "best_epoch", "inner_es_rmse", "n_parameters", "train_seconds"]
            ]
            .mean()
            .to_dict(orient="records")
        ),
        "figures": [str(p.as_posix()) for p in figs],
    }
    (out_dir / f"{subset_lc}_stage2b_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )

    print(f"\n  Stage 2B {subset} complete.", flush=True)
    if best_lstm_oof is not None:
        print(
            f"  Best LSTM OOF Truncated (N={n_cv_engines}): [{best_lstm_oof['feature_mode']}, {best_lstm_oof['rul_cap']}] "
            f"RMSE={best_lstm_oof['rmse_mean']:.2f}±{best_lstm_oof['rmse_std']:.2f}, "
            f"MAE={best_lstm_oof['mae_mean']:.2f}, S={best_lstm_oof['nasa_score_total_mean']:.1f}",
            flush=True,
        )
    if best_overall_oof is not None:
        print(
            f"  Best Overall OOF Truncated (N={n_cv_engines}): {best_overall_oof['model']} "
            f"[{best_overall_oof['feature_mode']}, {best_overall_oof['rul_cap']}] "
            f"RMSE={best_overall_oof['rmse_mean']:.2f}±{best_overall_oof['rmse_std']:.2f}",
            flush=True,
        )
    return summary


def finalize_subset_from_saved(cfg_path: str | Path) -> dict[str, Any]:
    """Recompute comparison CSV, figures, registry, and summary JSON from already-saved CSVs."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    subset = exp_cfg["subset"]
    subset_lc = subset.lower()
    out_dir = Path(f"experiments/stage2b/{subset_lc}")
    fig_dir = Path(f"reports/figures/stage2b/{subset_lc}")
    fig_dir.mkdir(parents=True, exist_ok=True)

    sp = json.loads(Path(exp_cfg["split_manifest"]).read_text(encoding="utf-8"))
    n_holdout_val = len(sp["holdout"]["val_units"])
    n_cv_engines = len(set(sp["holdout"]["train_units"]) | set(sp["holdout"]["val_units"]))

    cv_summary = pd.read_csv(out_dir / f"{subset_lc}_lstm_cv5_summary.csv")
    oof_summary = pd.read_csv(out_dir / f"{subset_lc}_lstm_oof_summary.csv")
    tab_cv_agg = pd.read_csv(out_dir / f"{subset_lc}_tabular_cv5_summary.csv")
    tab_oof_agg = pd.read_csv(out_dir / f"{subset_lc}_tabular_oof_summary.csv")
    bucket_df = pd.read_csv(out_dir / f"{subset_lc}_error_by_lifecycle_bucket.csv")
    diag_df = pd.read_csv(out_dir / f"{subset_lc}_lstm_training_diagnostics.csv")
    ablation_path = out_dir / f"{subset_lc}_regime_ablation.csv"
    ablation_records = pd.read_csv(ablation_path).to_dict(orient="records") if ablation_path.exists() else []

    return _finalize_subset_outputs(
        subset=subset,
        cfg_path=cfg_path,
        cfg=cfg,
        n_cv_engines=n_cv_engines,
        n_holdout_val=n_holdout_val,
        cv_summary=cv_summary,
        oof_summary=oof_summary,
        tab_cv_agg=tab_cv_agg,
        tab_oof_agg=tab_oof_agg,
        bucket_df=bucket_df,
        diag_df=diag_df,
        regime_ablation_records=ablation_records,
        out_dir=out_dir,
        fig_dir=fig_dir,
    )


def run_subset_benchmark(
    cfg_path: str | Path,
    stage1_cfg_path: str | Path = "configs/stage1_fd001.yaml",
) -> dict[str, Any]:
    """Run the full Stage 2B benchmark (LSTM + Stage 1 XGBoost/LightGBM) for one C-MAPSS subset."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    stage1_cfg = yaml.safe_load(Path(stage1_cfg_path).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    subset = exp_cfg["subset"]
    seeds: list[int] = [int(s) for s in exp_cfg["seeds"]]
    seed0 = seeds[0]
    trunc_seeds: list[int] = [int(s) for s in cfg["evaluation"]["truncation_seeds"]]
    seq_modes: list[str] = cfg["features"]["sequence_modes"]
    rul_caps: list[int | None] = [None if c is None else int(c) for c in cfg["targets"]["rul_caps"]]
    eval_cfg = cfg["evaluation"]
    early_d = float(eval_cfg["early_denom"])
    late_d = float(eval_cfg["late_denom"])
    max_rul_test = int(cfg["targets"]["test_range_rul_threshold"])

    verify_raw_manifest(exp_cfg["raw_dir"], "data/manifests/raw_checksums.json")
    df, _, _ = load_subset(subset, raw_dir=exp_cfg["raw_dir"])
    sp = json.loads(Path(exp_cfg["split_manifest"]).read_text(encoding="utf-8"))

    subset_lc = subset.lower()
    out_dir = Path(f"experiments/stage2b/{subset_lc}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(f"reports/figures/stage2b/{subset_lc}")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. LSTM Holdout evaluation (3 seeds × 2 modes × 2 caps = 12 fits)
    # -----------------------------------------------------------------------
    holdout_records: list[dict[str, Any]] = []
    holdout_diag_rows: list[dict[str, Any]] = []
    holdout_preds_seed0: dict[tuple[str, str], np.ndarray] = {}
    tr_df = _subset_by_units(df, sp["holdout"]["train_units"])
    va_df = _subset_by_units(df, sp["holdout"]["val_units"])
    n_holdout_val = int(va_df["unit_id"].nunique())

    for seq_mode in seq_modes:
        for rul_cap in rul_caps:
            cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
            for seed in seeds:
                print(f"[Stage 2B {subset} Holdout] mode={seq_mode} cap={cap_label} seed={seed}...", flush=True)
                rec, y_pred, _ = _fit_and_eval_lstm(tr_df, va_df, seq_mode, rul_cap, seed, cfg)
                holdout_records.append(rec)
                holdout_diag_rows.append(
                    {
                        "split": "holdout",
                        "fold": "holdout",
                        "feature_mode": seq_mode,
                        "rul_cap": cap_label,
                        "seed": seed,
                        "train_seconds": rec["train_seconds"],
                        **rec["diagnostics"],
                    }
                )
                if seed == seed0:
                    holdout_preds_seed0[(seq_mode, cap_label)] = y_pred

    holdout_flat = _flatten_records(holdout_records, split_tag="holdout")
    holdout_flat.to_csv(out_dir / f"{subset_lc}_lstm_holdout_metrics.csv", index=False)
    holdout_summary = _aggregate_holdout(holdout_flat)
    holdout_summary.to_csv(out_dir / f"{subset_lc}_lstm_holdout_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # 2. LSTM 5-fold CV (seed[0] × 2 modes × 2 caps × 5 folds = 20 fits)
    #    Predictions cached directly for OOF evaluation (no duplicate fits).
    # -----------------------------------------------------------------------
    cv_records: list[dict[str, Any]] = []
    cv_diag_rows: list[dict[str, Any]] = []
    oof_preds: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    model_name = str(cfg["model"]["name"])

    for fold_name, fold_spec in sp["cv_folds"].items():
        fold_tr = _subset_by_units(df, fold_spec["train_units"])
        fold_va = _subset_by_units(df, fold_spec["val_units"])
        y_va_uncap = add_training_rul(fold_va, cap=None)["rul"].to_numpy(dtype=np.float64)
        for seq_mode in seq_modes:
            for rul_cap in rul_caps:
                cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
                print(f"[Stage 2B {subset} CV] {fold_name} mode={seq_mode} cap={cap_label}...", flush=True)
                rec, y_pred_cv, _ = _fit_and_eval_lstm(fold_tr, fold_va, seq_mode, rul_cap, seed0, cfg)
                rec["fold"] = fold_name
                cv_records.append(rec)
                cv_diag_rows.append(
                    {
                        "split": "cv5",
                        "fold": fold_name,
                        "feature_mode": seq_mode,
                        "rul_cap": cap_label,
                        "seed": seed0,
                        "train_seconds": rec["train_seconds"],
                        **rec["diagnostics"],
                    }
                )
                oof_preds.setdefault((seq_mode, cap_label, model_name), []).append(
                    pd.DataFrame(
                        {
                            "unit_id": fold_va["unit_id"].to_numpy(),
                            "cycle": fold_va["cycle"].to_numpy(),
                            "y_true": y_va_uncap,
                            "y_pred": y_pred_cv,
                        }
                    )
                )

    cv_flat = _flatten_records(cv_records, split_tag="cv5")
    cv_flat.to_csv(out_dir / f"{subset_lc}_lstm_cv5_metrics.csv", index=False)
    cv_summary = _aggregate_cv(cv_flat)
    cv_summary.to_csv(out_dir / f"{subset_lc}_lstm_cv5_summary.csv", index=False)
    diag_df = pd.DataFrame(holdout_diag_rows + cv_diag_rows)
    diag_df.to_csv(out_dir / f"{subset_lc}_lstm_training_diagnostics.csv", index=False)

    # -----------------------------------------------------------------------
    # 3. OOF per-engine truncated draws (N = all CV engines, 5 truncation seeds)
    # -----------------------------------------------------------------------
    oof_draws, oof_summary = _evaluate_oof_pool(oof_preds, trunc_seeds, early_d, late_d, max_rul_test)
    oof_draws.to_csv(out_dir / f"{subset_lc}_lstm_oof_draws.csv", index=False)
    oof_summary.to_csv(out_dir / f"{subset_lc}_lstm_oof_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Stage 1 XGBoost & LightGBM comparison on identical splits & regime norm
    # -----------------------------------------------------------------------
    tab_ho_df, tab_ho_agg, tab_cv_df, tab_cv_agg, tab_oof_draws, tab_oof_agg, tab_preds_seed0 = (
        _run_tabular_benchmark(subset, df, sp, cfg, stage1_cfg)
    )
    tab_ho_df.to_csv(out_dir / f"{subset_lc}_tabular_holdout_metrics.csv", index=False)
    tab_ho_agg.to_csv(out_dir / f"{subset_lc}_tabular_holdout_summary.csv", index=False)
    tab_cv_df.to_csv(out_dir / f"{subset_lc}_tabular_cv5_metrics.csv", index=False)
    tab_cv_agg.to_csv(out_dir / f"{subset_lc}_tabular_cv5_summary.csv", index=False)
    tab_oof_draws.to_csv(out_dir / f"{subset_lc}_tabular_oof_draws.csv", index=False)
    tab_oof_agg.to_csv(out_dir / f"{subset_lc}_tabular_oof_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # 5. Lifecycle error breakdown reusing cached Holdout seed[0] predictions
    # -----------------------------------------------------------------------
    y_val_true = add_training_rul(va_df, cap=None)["rul"].to_numpy(dtype=np.float64)
    preds_by_label: dict[str, np.ndarray] = {
        f"lstm ({seq_mode}, {'uncapped' if c is None else f'cap_{c}'})": holdout_preds_seed0[
            (seq_mode, "uncapped" if c is None else f"cap_{c}")
        ]
        for seq_mode in seq_modes
        for c in rul_caps
    }
    preds_by_label.update(tab_preds_seed0)
    bucket_df, engine_df = _compute_lifecycle_error_breakdown(va_df, y_val_true, preds_by_label, early_d, late_d)
    bucket_df.to_csv(out_dir / f"{subset_lc}_error_by_lifecycle_bucket.csv", index=False)
    engine_df.to_csv(out_dir / f"{subset_lc}_error_by_engine.csv", index=False)

    # -----------------------------------------------------------------------
    # 6. Regime Normalization Ablation (H3) on multi-condition datasets
    # -----------------------------------------------------------------------
    regime_ablation_records: list[dict[str, Any]] = []
    if bool(cfg["features"]["use_regime_normalization"]):
        ablation_df = _run_regime_ablation(subset, tr_df, va_df, cfg, stage1_cfg, holdout_flat, tab_ho_df)
        ablation_df.to_csv(out_dir / f"{subset_lc}_regime_ablation.csv", index=False)
        regime_ablation_records = ablation_df.to_dict(orient="records")

    # -----------------------------------------------------------------------
    # 7. Figures & Registry & Summary JSON
    # -----------------------------------------------------------------------
    n_cv_engines = int(df["unit_id"].nunique())
    return _finalize_subset_outputs(
        subset=subset,
        cfg_path=cfg_path,
        cfg=cfg,
        n_cv_engines=n_cv_engines,
        n_holdout_val=n_holdout_val,
        cv_summary=cv_summary,
        oof_summary=oof_summary,
        tab_cv_agg=tab_cv_agg,
        tab_oof_agg=tab_oof_agg,
        bucket_df=bucket_df,
        diag_df=diag_df,
        regime_ablation_records=regime_ablation_records,
        out_dir=out_dir,
        fig_dir=fig_dir,
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _make_figures(
    subset: str,
    comparison_df: pd.DataFrame,
    bucket_df: pd.DataFrame,
    n_cv_engines: int,
    fig_dir: Path,
) -> list[Path]:
    subset_lc = subset.lower()
    trunc_slice = f"per_engine_truncated_{n_cv_engines}"
    figs: list[Path] = []

    # Figure 1: Model comparison (LSTM + Stage 1 XGBoost/LightGBM) on OOF Truncated & CV rul_le_145
    sub_oof = comparison_df[comparison_df["slice"] == trunc_slice].copy()
    sub_145 = comparison_df[comparison_df["slice"] == "rul_le_145"].copy()
    if len(sub_oof) > 0 and len(sub_145) > 0:
        for fr in (sub_oof, sub_145):
            fr["label"] = fr["model"] + " (" + fr["feature_mode"] + ")"
        order = (
            sub_oof[sub_oof["rul_cap"] == "cap_125"]
            .sort_values("rmse_mean")["label"]
            .tolist()
        )
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
        for ax, fr, title in [
            (axes[0], sub_oof, f"Pooled OOF Truncated (N={n_cv_engines}, 5 Draws): RMSE"),
            (axes[1], sub_145, "5-Fold CV Trajectory (RUL <= 145): RMSE"),
        ]:
            sns.barplot(
                data=fr, y="label", x="rmse_mean", hue="rul_cap", order=order,
                palette={"cap_125": "#1f77b4", "uncapped": "#ff7f0e"}, ax=ax,
            )
            ax.set_title(title)
            ax.set_ylabel("")
            ax.set_xlabel("RMSE (cycles)")
            if ax == axes[0] and ax.get_legend() is not None:
                ax.get_legend().remove()
            elif ax == axes[1]:
                ax.legend(title="Target Cap", loc="lower right")
        fig.suptitle(f"Stage 2B {subset}: LSTM vs. Stage 1 XGBoost / LightGBM", y=1.02)
        fig.tight_layout()
        p1 = fig_dir / f"01_{subset_lc}_model_comparison.png"
        fig.savefig(p1, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figs.append(p1)

    # Figure 2: OOF truncated RMSE comparison across cap_125 variants + PHM08 mean score
    oof_cap = sub_oof[sub_oof["rul_cap"] == "cap_125"].sort_values("rmse_mean").copy()
    if len(oof_cap) > 0:
        oof_cap["label"] = oof_cap["model"] + "\n(" + oof_cap["feature_mode"] + ")"
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
        x = np.arange(len(oof_cap))
        colors = ["#1f77b4" if "baselined" in str(r) else ("#ff9800" if r == "seq_raw" else "#2ca02c")
                  for r in oof_cap["feature_mode"]]
        axes[0].bar(x, oof_cap["rmse_mean"], yerr=oof_cap["rmse_std"], color=colors, capsize=4, alpha=0.88)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(oof_cap["label"], fontsize=8)
        axes[0].set_ylabel("RMSE (cycles)")
        axes[0].set_title(f"{subset} cap_125 — OOF Truncated RMSE (N={n_cv_engines})")

        phm_err = oof_cap["nasa_score_mean_std"] if "nasa_score_mean_std" in oof_cap.columns else None
        axes[1].bar(
            x,
            oof_cap["nasa_score_mean_mean"],
            yerr=phm_err,
            color=colors,
            capsize=4,
            alpha=0.88,
        )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(oof_cap["label"], fontsize=8)
        axes[1].set_ylabel("Mean PHM08 Score (lower=better)")
        axes[1].set_title(f"{subset} cap_125 — Mean PHM08 Score (N={n_cv_engines})")

        fig.tight_layout()
        p2 = fig_dir / f"02_{subset_lc}_oof_cap125_rmse_and_phm08.png"
        fig.savefig(p2, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figs.append(p2)

    # Figure 3: Lifecycle bucket RMSE for cap_125 models on Holdout
    cap_buckets = bucket_df[bucket_df["config"].str.contains("cap_125")].copy()
    if len(cap_buckets) > 0:
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        sns.barplot(data=cap_buckets, x="rul_bucket", y="rmse", hue="config", ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("RMSE (cycles)")
        ax.set_xlabel("True Uncapped RUL Bucket")
        ax.set_title(f"{subset} Holdout — Lifecycle Error Breakdown (cap_125 Models)")
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        p3 = fig_dir / f"03_{subset_lc}_lifecycle_buckets.png"
        fig.savefig(p3, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figs.append(p3)

    return figs


def build_cross_dataset_summary() -> pd.DataFrame:
    """Aggregate FD001 (read-only Stage 1/2A) with FD002–FD004 (Stage 2B) OOF & CV benchmarks."""
    rows: list[dict[str, Any]] = []

    # FD001 (frozen Stage 1 + Stage 2A — read-only)
    s2a_oof = pd.read_csv("experiments/stage2a/fd001_lstm_oof_per_engine_summary.csv")
    s1_oof = pd.read_csv("experiments/stage1/fd001_oof_per_engine_summary.csv")
    for src_df in (
        s2a_oof[(s2a_oof["eval_unit"] == "per_engine_truncated_100") & (s2a_oof["rul_cap"] == "cap_125")],
        s1_oof[(s1_oof["eval_unit"] == "per_engine_truncated_100") & (s1_oof["rul_cap"] == "cap_125")
               & (s1_oof["feature_mode"] == "causal_temporal") & (s1_oof["model"].isin(["xgboost", "lightgbm"]))],
    ):
        for _, r in src_df.iterrows():
            rows.append({
                "subset": "FD001", "n_engines": int(r["n_engines"]),
                "model": r["model"], "feature_mode": r["feature_mode"], "rul_cap": r["rul_cap"],
                "rmse_mean": r["rmse_mean"], "rmse_std": r["rmse_std"],
                "mae_mean": r["mae_mean"], "r2_mean": r["r2_mean"],
                "nasa_score_mean_mean": r["nasa_score_mean_mean"],
                "nasa_score_total_mean": r["nasa_score_total_mean"],
                "mean_bias_mean": r["mean_bias_mean"],
            })

    # FD002–FD004 (Stage 2B)
    for subset in ("FD002", "FD003", "FD004"):
        sub_lc = subset.lower()
        for fname in (f"{sub_lc}_lstm_oof_summary.csv", f"{sub_lc}_tabular_oof_summary.csv"):
            fpath = Path(f"experiments/stage2b/{sub_lc}/{fname}")
            if not fpath.exists():
                continue
            df_o = pd.read_csv(fpath)
            sub_rows = df_o[
                df_o["eval_unit"].str.startswith("per_engine_truncated_")
                & (df_o["rul_cap"] == "cap_125")
                & (df_o["feature_mode"].isin(["seq_baselined", "seq_raw", "causal_temporal"]))
            ]
            for _, r in sub_rows.iterrows():
                rows.append({
                    "subset": subset, "n_engines": int(r["n_engines"]),
                    "model": r["model"], "feature_mode": r["feature_mode"], "rul_cap": r["rul_cap"],
                    "rmse_mean": r["rmse_mean"], "rmse_std": r["rmse_std"],
                    "mae_mean": r["mae_mean"], "r2_mean": r["r2_mean"],
                    "nasa_score_mean_mean": r["nasa_score_mean_mean"],
                    "nasa_score_total_mean": r["nasa_score_total_mean"],
                    "mean_bias_mean": r["mean_bias_mean"],
                })

    cross_df = pd.DataFrame(rows)
    if len(cross_df) > 0:
        cross_df["label"] = cross_df["model"] + " (" + cross_df["feature_mode"] + ")"
        cross_path = Path("experiments/stage2b/cross_dataset_comparison.csv")
        cross_path.parent.mkdir(parents=True, exist_ok=True)
        cross_df.to_csv(cross_path, index=False)

        subset_order = ["FD001", "FD002", "FD003", "FD004"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
        sns.barplot(data=cross_df, x="subset", y="rmse_mean", hue="label", order=subset_order, ax=axes[0])
        axes[0].set_title("Cross-Dataset OOF Truncated RMSE (cap_125)")
        axes[0].set_ylabel("RMSE (cycles, lower=better)")
        axes[0].set_xlabel("C-MAPSS Subset")
        axes[0].legend(fontsize=8)

        sns.barplot(data=cross_df, x="subset", y="nasa_score_mean_mean", hue="label", order=subset_order, ax=axes[1])
        axes[1].set_title("Cross-Dataset OOF Mean PHM08 Score (cap_125)")
        axes[1].set_ylabel("Mean PHM08 Score (lower=better)")
        axes[1].set_xlabel("C-MAPSS Subset")
        if axes[1].get_legend() is not None:
            axes[1].get_legend().remove()

        fig.suptitle("TurbofanGuard Cross-Dataset Benchmark (FD001–FD004, Per-Engine Truncated OOF)", y=1.02)
        fig.tight_layout()
        fig_out = Path("reports/figures/stage2b/00_cross_dataset_comparison.png")
        fig_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_out, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return cross_df
