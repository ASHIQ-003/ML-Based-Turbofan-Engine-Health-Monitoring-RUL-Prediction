"""Stage 3 Part A — Validation checkpoints, independent conformal UQ, and model freezing.

CRITICAL ISOLATION GUARANTEE:
This module NEVER reads `RUL_FD00*.txt` or `test_FD00*.txt`. It loads only `train_FD00*.txt`
via `load_cmapss_table` and verifies raw file integrity via `verify_raw_manifest`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from turboguard.data.ingest import compute_file_hashes, load_cmapss_table, verify_raw_manifest
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.evaluation.checkpoints import (
    evaluate_checkpoint_predictions,
    run_checkpoint_inference,
)
from turboguard.evaluation.uncertainty import SplitConformalCalibrator, evaluate_intervals
from turboguard.features.preprocessing import FoldPreprocessor
from turboguard.models.lstm import CausalLSTMNet, LSTMSequenceRegressor
from turboguard.models.registry import build_model
from turboguard.pipelines.stage1_fd001 import _subset_by_units, select_truncated_engine_indices

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})


def build_three_way_engine_split(
    unit_ids: np.ndarray,
    fit_fraction: float = 0.60,
    cal_fraction: float = 0.20,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Deterministically partition engines into disjoint fit, calibration, and val-assessment sets."""
    unique_units = np.sort(np.unique(unit_ids).astype(np.int64))
    n_total = len(unique_units)
    n_fit = int(round(n_total * fit_fraction))
    n_cal = int(round(n_total * cal_fraction))
    n_val = n_total - n_fit - n_cal
    if n_fit < 5 or n_cal < 1 or n_val < 1:
        raise ValueError(f"Invalid 3-way split sizes for n_total={n_total}: {(n_fit, n_cal, n_val)}")

    perm = np.random.default_rng(seed).permutation(unique_units)
    fit_units = np.sort(perm[:n_fit])
    cal_units = np.sort(perm[n_fit : n_fit + n_cal])
    val_units = np.sort(perm[n_fit + n_cal :])

    assert_engine_disjoint(fit_units, cal_units)
    assert_engine_disjoint(fit_units, val_units)
    assert_engine_disjoint(cal_units, val_units)
    return {
        "fit_units": [int(u) for u in fit_units],
        "cal_units": [int(u) for u in cal_units],
        "val_units": [int(u) for u in val_units],
    }


def _truncate_df_at_indices(df: pd.DataFrame, selected_indices: np.ndarray) -> pd.DataFrame:
    """Physically truncate each engine's trajectory at its selected cutoff cycle."""
    sel_rows = df.loc[selected_indices, ["unit_id", "cycle"]]
    cutoff_map = dict(zip(sel_rows["unit_id"].astype(int), sel_rows["cycle"].astype(int)))
    work = df.loc[df["unit_id"].isin(cutoff_map)].copy()
    cutoffs = work["unit_id"].map(cutoff_map).to_numpy(dtype=np.int64)
    return work.loc[work["cycle"].to_numpy(dtype=np.int64) <= cutoffs].sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def _predict_lstm_ensemble(models: list[LSTMSequenceRegressor], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (ensemble_mean, ensemble_std) predictions for `df`."""
    preds = np.stack([np.clip(m.predict(df), a_min=0.0, a_max=None) for m in models], axis=0)
    return np.mean(preds, axis=0), np.std(preds, axis=0)


def _predict_tabular_ensemble(
    models: list[tuple[FoldPreprocessor, Any]],
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ensemble_mean, ensemble_std) predictions for tabular comparator models."""
    preds = []
    for prep, model in models:
        x = prep.transform(df)
        p = np.clip(model.predict(x), a_min=0.0, a_max=None)
        preds.append(p)
    arr = np.stack(preds, axis=0)
    return np.mean(arr, axis=0), np.std(arr, axis=0)


def save_frozen_lstm(reg: LSTMSequenceRegressor, out_dir: Path, seed: int) -> list[Path]:
    """Serialize LSTM state_dict and preprocessor metadata separately for clean reload."""
    assert reg.model_ is not None and reg.seq_prep_ is not None
    weights_path = out_dir / f"lstm_seed_{seed}_weights.pt"
    meta_path = out_dir / f"lstm_seed_{seed}_meta.joblib"
    torch.save(reg.model_.state_dict(), weights_path)
    meta = {
        "init_kwargs": {
            "sequence_mode": reg.sequence_mode,
            "seq_len": reg.seq_len,
            "init_baseline_cycles": reg.init_baseline_cycles,
            "include_cycle": reg.include_cycle,
            "std_threshold": reg.std_threshold,
            "use_regime_normalization": reg.use_regime_normalization,
            "n_regimes": reg.n_regimes,
            "scale_features": reg.scale_features,
            "hidden_size": reg.hidden_size,
            "num_layers": reg.num_layers,
            "dropout": reg.dropout,
            "learning_rate": reg.learning_rate,
            "weight_decay": reg.weight_decay,
            "batch_size": reg.batch_size,
            "max_epochs": reg.max_epochs,
            "patience": reg.patience,
            "early_stop_val_fraction": reg.early_stop_val_fraction,
            "grad_clip_norm": reg.grad_clip_norm,
            "seed": reg.seed,
        },
        "input_size": len(reg.seq_prep_.feature_names_),
        "seq_prep": reg.seq_prep_,
        "y_shift": float(reg.y_shift_),
        "y_scale": float(reg.y_scale_),
        "inner_fit_units": reg.inner_fit_units_,
        "inner_es_units": reg.inner_es_units_,
        "diagnostics": reg.diagnostics_,
    }
    joblib.dump(meta, meta_path)
    return [weights_path, meta_path]


def load_frozen_lstm(out_dir: Path, seed: int) -> LSTMSequenceRegressor:
    """Reload a frozen LSTMSequenceRegressor from serialized weights + metadata."""
    weights_path = out_dir / f"lstm_seed_{seed}_weights.pt"
    meta_path = out_dir / f"lstm_seed_{seed}_meta.joblib"
    meta = joblib.load(meta_path)
    reg = LSTMSequenceRegressor(**meta["init_kwargs"])
    reg.seq_prep_ = meta["seq_prep"]
    reg.y_shift_ = float(meta["y_shift"])
    reg.y_scale_ = float(meta["y_scale"])
    reg.inner_fit_units_ = meta["inner_fit_units"]
    reg.inner_es_units_ = meta["inner_es_units"]
    reg.diagnostics_ = meta["diagnostics"]
    net = CausalLSTMNet(
        input_size=int(meta["input_size"]),
        hidden_size=reg.hidden_size,
        num_layers=reg.num_layers,
        dropout=reg.dropout,
    )
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    net.eval()
    reg.model_ = net
    return reg


def _get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _make_stage3_figures(ckpt_df: pd.DataFrame, uq_df: pd.DataFrame, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # Figure 1: Checkpoint RMSE (LSTM vs Frozen Tabular) across FD001-FD004
    sub_frac = ckpt_df[
        (ckpt_df["checkpoint_type"] == "retrospective_life_fraction")
        & (ckpt_df["target_type"] == "capped_125")
    ].copy()
    if not sub_frac.empty:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
        for ax, subset in zip(axes, ["FD001", "FD002", "FD003", "FD004"]):
            part = sub_frac[sub_frac["subset"] == subset]
            for role, label in [("lstm", "LSTM (seq_baselined)"), ("tabular", "Tabular Comparator")]:
                rp = part[part["model_role"] == role].sort_values("checkpoint_value")
                ax.plot(rp["checkpoint_label"], rp["rmse"], marker="o", linewidth=2, label=label)
            ax.set_title(f"{subset} (Capped-125)")
            ax.set_xlabel("Retrospective Life Fraction")
        axes[0].set_ylabel("Validation RMSE (cycles)")
        axes[0].legend(fontsize=8)
        fig.suptitle("Stage 3 Validation: Retrospective Life-Fraction Checkpoint RMSE", y=1.02)
        fig.tight_layout()
        p1 = fig_dir / "01_stage3_checkpoint_rmse.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        paths.append(p1.as_posix())

    # Figure 2: UQ PICP and MPIW across life-fraction checkpoints (95% confidence, LSTM)
    uq_frac = uq_df[
        (uq_df["checkpoint_type"] == "retrospective_life_fraction")
        & (uq_df["model_role"] == "lstm")
        & (uq_df["confidence"] == 0.95)
    ].copy()
    if not uq_frac.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for subset in ["FD001", "FD002", "FD003", "FD004"]:
            sp_std = uq_frac[(uq_frac["subset"] == subset) & (uq_frac["conformal_method"] == "normalized")].sort_values("checkpoint_value")
            axes[0].plot(sp_std["checkpoint_label"], sp_std["picp"], marker="o", label=subset)
            axes[1].plot(sp_std["checkpoint_label"], sp_std["mpiw"], marker="s", label=subset)
        axes[0].axhline(0.95, color="black", linestyle="--", linewidth=1, label="Nominal 0.95")
        axes[0].set_title("95% Normalized Split Conformal — PICP")
        axes[0].set_ylabel("Empirical Coverage (PICP)")
        axes[0].set_ylim(0.5, 1.05)
        axes[0].legend(fontsize=8)
        axes[1].set_title("95% Normalized Split Conformal — MPIW")
        axes[1].set_ylabel("Mean Interval Width (cycles)")
        axes[1].legend(fontsize=8)
        fig.suptitle("Stage 3 Validation Uncertainty (Independent Cal/Val Engines)", y=1.02)
        fig.tight_layout()
        p2 = fig_dir / "02_stage3_uq_coverage_and_width.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        paths.append(p2.as_posix())

    return paths


def run_stage3_prepare(cfg_path: str | Path = "configs/stage3_eval.yaml") -> dict[str, Any]:
    """Run Stage 3 Part A: 3-way splits, frozen training, checkpoints, conformal UQ, and manifest."""
    cfg_file = Path(cfg_path)
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    stage1_cfg = yaml.safe_load(Path(exp_cfg["stage1_config"]).read_text(encoding="utf-8"))

    raw_dir = Path(exp_cfg["raw_dir"])
    manifest_path = Path(exp_cfg["manifest_path"])
    verify_raw_manifest(raw_dir, manifest_path)
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir = Path(exp_cfg["output_dir"])
    frozen_root = out_dir / "frozen"
    fig_dir = Path(exp_cfg["figure_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_root.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in exp_cfg["seeds"]]
    life_fractions = [float(f) for f in cfg["checkpoints"]["life_fractions"]]
    fixed_cycles = [int(c) for c in cfg["checkpoints"]["fixed_cycles"]]
    rul_cap = int(cfg["checkpoints"]["rul_cap"])
    conf_levels = tuple(float(c) for c in cfg["uncertainty"]["confidence_levels"])
    scale_floor = float(cfg["uncertainty"]["scale_floor"])
    cal_trunc_seed = int(cfg["uncertainty"]["calibration_trunc_seed"])
    cal_min_rul = int(cfg["uncertainty"]["calibration_min_rul"])
    cal_max_rul = int(cfg["uncertainty"]["calibration_max_rul"])
    early_d = float(cfg["evaluation"]["early_denom"])
    late_d = float(cfg["evaluation"]["late_denom"])

    ckpt_rows_all: list[dict[str, Any]] = []
    uq_rows_all: list[dict[str, Any]] = []
    subset_summaries: dict[str, Any] = {}
    artifact_checksums: dict[str, str] = {}
    split_records: dict[str, Any] = {}
    config_hashes: dict[str, str] = {
        cfg_file.as_posix(): compute_file_hashes(cfg_file)["sha256"],
        Path(exp_cfg["stage1_config"]).as_posix(): compute_file_hashes(Path(exp_cfg["stage1_config"]))["sha256"],
    }

    for subset, sub_cfg in cfg["subsets"].items():
        print(f"\n=== Stage 3 Part A: {subset} ===", flush=True)
        sub_lc = subset.lower()
        sub_frozen_dir = frozen_root / sub_lc
        sub_frozen_dir.mkdir(parents=True, exist_ok=True)

        stage2_cfg_path = Path(sub_cfg["stage2_config"])
        config_hashes[stage2_cfg_path.as_posix()] = compute_file_hashes(stage2_cfg_path)["sha256"]
        stage2_cfg = yaml.safe_load(stage2_cfg_path.read_text(encoding="utf-8"))

        # CRITICAL: Load ONLY train_{subset}.txt — never open test_{subset}.txt or RUL_{subset}.txt!
        train_full_df = load_cmapss_table(raw_dir / f"train_{subset}.txt")

        splits = build_three_way_engine_split(
            train_full_df["unit_id"].to_numpy(),
            fit_fraction=float(exp_cfg["fit_fraction"]),
            cal_fraction=float(exp_cfg["cal_fraction"]),
            seed=int(exp_cfg["split_seed"]),
        )
        split_records[subset] = splits
        split_path = sub_frozen_dir / "split_engines.json"
        split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
        artifact_checksums[split_path.as_posix()] = compute_file_hashes(split_path)["sha256"]

        fit_df = _subset_by_units(train_full_df, splits["fit_units"])
        cal_df = _subset_by_units(train_full_df, splits["cal_units"])
        val_df = _subset_by_units(train_full_df, splits["val_units"])

        y_fit_cap = add_training_rul(fit_df, cap=rul_cap)["rul"].to_numpy(dtype=np.float64)

        # 1. Fit frozen LSTM (seq_baselined, cap_125) 3-seed ensemble strictly on fit_df
        feat_cfg = stage2_cfg["features"]
        m_cfg = stage2_cfg["model"]
        use_regime = bool(sub_cfg["use_regime_normalization"])
        n_regimes = int(sub_cfg.get("n_regimes", 6))

        lstm_models: list[LSTMSequenceRegressor] = []
        for seed in seeds:
            print(f"[Stage 3 {subset}] Fitting LSTM seq_baselined cap_125 seed={seed} on {len(splits['fit_units'])} fit engines...", flush=True)
            reg = LSTMSequenceRegressor(
                sequence_mode="seq_baselined",
                seq_len=int(feat_cfg["sequence_length"]),
                init_baseline_cycles=int(feat_cfg["init_baseline_cycles"]),
                include_cycle=bool(feat_cfg["include_cycle"]),
                std_threshold=float(feat_cfg["std_threshold"]),
                use_regime_normalization=use_regime,
                n_regimes=n_regimes,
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
            reg.fit(fit_df, y_fit_cap)
            assert_engine_disjoint(reg.inner_fit_units_, splits["cal_units"])
            assert_engine_disjoint(reg.inner_es_units_, splits["cal_units"])
            assert_engine_disjoint(reg.inner_fit_units_, splits["val_units"])
            assert_engine_disjoint(reg.inner_es_units_, splits["val_units"])
            lstm_models.append(reg)
            for p in save_frozen_lstm(reg, sub_frozen_dir, seed):
                artifact_checksums[p.as_posix()] = compute_file_hashes(p)["sha256"]

        # 2. Fit frozen Tabular comparator (XGBoost for FD001-FD003, LightGBM for FD004) on fit_df
        tab_name = str(sub_cfg["tabular_comparator"])
        tab_spec = stage1_cfg["models"][tab_name]
        tab_models: list[tuple[FoldPreprocessor, Any]] = []
        tab_prep = FoldPreprocessor(
            feature_mode="causal_temporal",
            rolling_windows=tuple(int(w) for w in stage1_cfg["features"]["rolling_windows"]),
            init_baseline_cycles=int(stage1_cfg["features"]["init_baseline_cycles"]),
            include_cycle=bool(stage1_cfg["features"]["include_cycle"]),
            std_threshold=float(stage1_cfg["features"]["std_threshold"]),
            use_regime_normalization=use_regime,
            n_regimes=n_regimes,
            scale_features=bool(stage1_cfg["features"]["scale_features"]),
            seed=seeds[0],
        )
        x_fit_tab = tab_prep.fit_transform(fit_df)
        for seed in seeds:
            model = build_model(tab_name, tab_spec, seed=seed)
            model.fit(x_fit_tab, y_fit_cap)
            tab_models.append((tab_prep, model))
            tab_path = sub_frozen_dir / f"tabular_{tab_name}_seed_{seed}.joblib"
            joblib.dump({"prep": tab_prep, "model": model, "model_name": tab_name}, tab_path)
            artifact_checksums[tab_path.as_posix()] = compute_file_hashes(tab_path)["sha256"]

        # 3. Conformal calibration strictly on independent cal_df (1 truncated point per cal engine)
        y_cal_uncap_all = add_training_rul(cal_df, cap=None)["rul"].to_numpy(dtype=np.float64)
        cal_trunc_idx = select_truncated_engine_indices(
            cal_df, y_cal_uncap_all, min_rul=cal_min_rul, max_rul=cal_max_rul, seed=cal_trunc_seed
        )
        cal_trunc_df = _truncate_df_at_indices(cal_df, cal_trunc_idx)
        cal_is_last = (cal_trunc_df["cycle"] == cal_trunc_df.groupby("unit_id")["cycle"].transform("max")).to_numpy()
        y_cal_uncap = add_training_rul(cal_df, cap=None).loc[cal_trunc_idx].sort_values("unit_id")["rul"].to_numpy(dtype=np.float64)
        y_cal_cap = np.clip(y_cal_uncap, a_min=0.0, a_max=float(rul_cap))

        cal_lstm_mean_all, cal_lstm_std_all = _predict_lstm_ensemble(lstm_models, cal_trunc_df)
        cal_lstm_mean = cal_lstm_mean_all[cal_is_last]
        cal_lstm_std = cal_lstm_std_all[cal_is_last]

        cal_tab_mean_all, cal_tab_std_all = _predict_tabular_ensemble(tab_models, cal_trunc_df)
        cal_tab_mean = cal_tab_mean_all[cal_is_last]
        cal_tab_std = cal_tab_std_all[cal_is_last]

        calibrators = {
            "lstm": {
                "standard": SplitConformalCalibrator(conf_levels, normalized=False, scale_floor=scale_floor).fit(y_cal_cap, cal_lstm_mean),
                "normalized": SplitConformalCalibrator(conf_levels, normalized=True, scale_floor=scale_floor).fit(y_cal_cap, cal_lstm_mean, scale=cal_lstm_std),
            },
            "tabular": {
                "standard": SplitConformalCalibrator(conf_levels, normalized=False, scale_floor=scale_floor).fit(y_cal_cap, cal_tab_mean),
                "normalized": SplitConformalCalibrator(conf_levels, normalized=True, scale_floor=scale_floor).fit(y_cal_cap, cal_tab_mean, scale=cal_tab_std),
            },
        }
        cal_path = sub_frozen_dir / "conformal_calibrators.json"
        cal_payload = {
            "subset": subset,
            "calibration_n_engines": int(len(splits["cal_units"])),
            "target_type": f"capped_{rul_cap}",
            "lstm": {k: v.to_dict() for k, v in calibrators["lstm"].items()},
            "tabular": {k: v.to_dict() for k, v in calibrators["tabular"].items()},
        }
        cal_path.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
        artifact_checksums[cal_path.as_posix()] = compute_file_hashes(cal_path)["sha256"]

        # 4. Evaluate on independent val_df at retrospective life-fraction & fixed-cycle checkpoints
        for role, model_label, pred_fn in [
            ("lstm", "lstm (seq_baselined, cap_125)", lambda d: _predict_lstm_ensemble(lstm_models, d)),
            ("tabular", f"{tab_name} (causal_temporal, cap_125)", lambda d: _predict_tabular_ensemble(tab_models, d)),
        ]:
            # Capture both mean and std via a closure cache per truncated DataFrame call
            std_cache: dict[str, np.ndarray] = {}

            def _mean_only(d: pd.DataFrame, _fn=pred_fn, _cache=std_cache) -> np.ndarray:
                m, s = _fn(d)
                _cache["last_std"] = s
                return m

            # Run causal checkpoint inference (physically truncates val_df before prediction)
            for frac in life_fractions:
                from turboguard.evaluation.checkpoints import truncate_at_life_fraction

                trunc_df, ckpt_rows, y_cap, y_uncap = truncate_at_life_fraction(val_df, frac, rul_cap=rul_cap)
                m_all, s_all = pred_fn(trunc_df)
                is_ckpt = (trunc_df["cycle"] == trunc_df.groupby("unit_id")["cycle"].transform("max")).to_numpy()
                y_pred = np.clip(m_all[is_ckpt], a_min=0.0, a_max=None)
                y_std = s_all[is_ckpt]
                _record_ckpt_and_uq(
                    ckpt_rows_all, uq_rows_all, subset, role, model_label,
                    "retrospective_life_fraction", f"{int(round(frac * 100))}%", float(frac),
                    y_cap, y_uncap, y_pred, y_std, calibrators[role], conf_levels, early_d, late_d,
                )

            for cyc in fixed_cycles:
                from turboguard.evaluation.checkpoints import truncate_at_fixed_cycle

                trunc_df, ckpt_rows, y_cap, y_uncap = truncate_at_fixed_cycle(val_df, cyc, rul_cap=rul_cap)
                if len(ckpt_rows) == 0:
                    continue
                m_all, s_all = pred_fn(trunc_df)
                is_ckpt = (trunc_df["cycle"] == cyc).to_numpy()
                y_pred = np.clip(m_all[is_ckpt], a_min=0.0, a_max=None)
                y_std = s_all[is_ckpt]
                _record_ckpt_and_uq(
                    ckpt_rows_all, uq_rows_all, subset, role, model_label,
                    "fixed_operating_cycle", f"cycle_{cyc}", float(cyc),
                    y_cap, y_uncap, y_pred, y_std, calibrators[role], conf_levels, early_d, late_d,
                )

            # Also evaluate per_engine_truncated on val_df (matching test-like random truncation)
            y_val_uncap_all = add_training_rul(val_df, cap=None)["rul"].to_numpy(dtype=np.float64)
            val_trunc_idx = select_truncated_engine_indices(
                val_df, y_val_uncap_all, min_rul=cal_min_rul, max_rul=cal_max_rul, seed=cal_trunc_seed
            )
            val_trunc_df = _truncate_df_at_indices(val_df, val_trunc_idx)
            val_is_last = (val_trunc_df["cycle"] == val_trunc_df.groupby("unit_id")["cycle"].transform("max")).to_numpy()
            y_val_uncap = add_training_rul(val_df, cap=None).loc[val_trunc_idx].sort_values("unit_id")["rul"].to_numpy(dtype=np.float64)
            y_val_cap = np.clip(y_val_uncap, a_min=0.0, a_max=float(rul_cap))
            m_all, s_all = pred_fn(val_trunc_df)
            y_pred = np.clip(m_all[val_is_last], a_min=0.0, a_max=None)
            y_std = s_all[val_is_last]
            _record_ckpt_and_uq(
                ckpt_rows_all, uq_rows_all, subset, role, model_label,
                "per_engine_truncated", "per_engine_truncated", 0.0,
                y_val_cap, y_val_uncap, y_pred, y_std, calibrators[role], conf_levels, early_d, late_d,
            )

        subset_summaries[subset] = {
            "n_fit_engines": len(splits["fit_units"]),
            "n_cal_engines": len(splits["cal_units"]),
            "n_val_engines": len(splits["val_units"]),
            "tabular_comparator": tab_name,
            "use_regime_normalization": use_regime,
            "lstm_calibrator": cal_payload["lstm"],
            "tabular_calibrator": cal_payload["tabular"],
        }

    ckpt_df = pd.DataFrame(ckpt_rows_all)
    uq_df = pd.DataFrame(uq_rows_all)
    ckpt_df.to_csv(out_dir / "stage3_val_checkpoint_metrics.csv", index=False)
    uq_df.to_csv(out_dir / "stage3_val_uq_metrics.csv", index=False)

    figures = _make_stage3_figures(ckpt_df, uq_df, fig_dir)

    freeze_manifest = {
        "stage": "stage3_part_a_frozen",
        "git_commit": _get_git_commit(),
        "seeds": seeds,
        "config_sha256": config_hashes,
        "raw_train_sha256": {
            f"train_{s}.txt": raw_manifest["files"][f"train_{s}.txt"]["sha256"]
            for s in cfg["subsets"]
        },
        "subsets": subset_summaries,
        "splits": split_records,
        "artifact_checksums": artifact_checksums,
        "figures": figures,
    }
    (out_dir / "freeze_manifest.json").write_text(json.dumps(freeze_manifest, indent=2), encoding="utf-8")
    print(f"\nStage 3 Part A complete. Freeze manifest written to {out_dir / 'freeze_manifest.json'}")
    return freeze_manifest


def _record_ckpt_and_uq(
    ckpt_rows: list[dict[str, Any]],
    uq_rows: list[dict[str, Any]],
    subset: str,
    role: str,
    model_label: str,
    ckpt_type: str,
    ckpt_label: str,
    ckpt_val: float,
    y_cap: np.ndarray,
    y_uncap: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    cal_dict: dict[str, SplitConformalCalibrator],
    conf_levels: tuple[float, ...],
    early_d: float,
    late_d: float,
) -> None:
    for tgt_name, y_t in [("capped_125", y_cap), ("uncapped", y_uncap)]:
        m = evaluate_checkpoint_predictions(y_t, y_pred, early_denom=early_d, late_denom=late_d)
        ckpt_rows.append(
            {
                "subset": subset,
                "model_role": role,
                "model_label": model_label,
                "checkpoint_type": ckpt_type,
                "checkpoint_label": ckpt_label,
                "checkpoint_value": ckpt_val,
                "target_type": tgt_name,
                **m,
            }
        )
    for method_name, cal in cal_dict.items():
        scale_arg = y_std if cal.normalized else None
        for conf in conf_levels:
            lo, hi = cal.predict_interval(y_pred, confidence=conf, scale=scale_arg, clip_lower_zero=True)
            iv = evaluate_intervals(y_cap, lo, hi)
            uq_rows.append(
                {
                    "subset": subset,
                    "model_role": role,
                    "model_label": model_label,
                    "checkpoint_type": ckpt_type,
                    "checkpoint_label": ckpt_label,
                    "checkpoint_value": ckpt_val,
                    "target_type": "capped_125",
                    "conformal_method": method_name,
                    "confidence": float(conf),
                    "n_cal": int(cal.n_cal_),
                    "quantile": float(cal.quantiles_[float(conf)]),
                    **iv,
                }
            )
