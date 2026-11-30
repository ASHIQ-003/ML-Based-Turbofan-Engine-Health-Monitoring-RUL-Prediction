"""Stage 2A sequential LSTM benchmark on FD001 using identical engine-disjoint splits."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from turboguard.data.ingest import load_subset, verify_raw_manifest
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.evaluation.metrics import evaluate_predictions
from turboguard.models.lstm import LSTMSequenceRegressor
from turboguard.pipelines.stage1_fd001 import (
    _compute_lifecycle_error_breakdown,
    _evaluate_slices,
    _flatten_records,
    _subset_by_units,
    select_terminal_cycle_indices,
    select_truncated_engine_indices,
)


plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})


def _build_lstm(sequence_mode: str, seed: int, cfg: dict[str, Any]) -> LSTMSequenceRegressor:
    feat_cfg = cfg["features"]
    m_cfg = cfg["model"]
    return LSTMSequenceRegressor(
        sequence_mode=sequence_mode,
        seq_len=int(feat_cfg["sequence_length"]),
        init_baseline_cycles=int(feat_cfg["init_baseline_cycles"]),
        include_cycle=bool(feat_cfg["include_cycle"]),
        std_threshold=float(feat_cfg["std_threshold"]),
        use_regime_normalization=bool(feat_cfg["use_regime_normalization"]),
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
) -> tuple[dict[str, Any], np.ndarray, LSTMSequenceRegressor]:
    """Fit an LSTM strictly inside `train_df` and evaluate on uncapped `val_df` truth."""
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())
    y_train = add_training_rul(train_df, cap=rul_cap)["rul"].to_numpy(dtype=np.float64)
    y_val_uncapped = add_training_rul(val_df, cap=None)["rul"].to_numpy(dtype=np.float64)

    reg = _build_lstm(sequence_mode=sequence_mode, seed=seed, cfg=cfg)
    t0 = time.perf_counter()
    reg.fit(train_df, y_train)
    train_seconds = time.perf_counter() - t0

    # Leakage guard: validate early-stopping units remain disjoint from outer val units.
    assert_engine_disjoint(reg.inner_fit_units_, val_df["unit_id"].unique())
    assert_engine_disjoint(reg.inner_es_units_, val_df["unit_id"].unique())

    y_pred = np.clip(reg.predict(val_df), a_min=0.0, a_max=None)
    eval_cfg = cfg["evaluation"]
    slice_metrics = _evaluate_slices(
        val_df,
        y_val_uncapped,
        y_pred,
        early_denom=float(eval_cfg["early_denom"]),
        late_denom=float(eval_cfg["late_denom"]),
        test_range_threshold=int(cfg["targets"]["test_range_rul_threshold"]),
        truncation_seed=int(cfg["experiment"]["seeds"][0]),
    )
    assert reg.seq_prep_ is not None
    record = {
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


def _build_stage1_vs_stage2a_table(
    stage1_cv_path: str | Path,
    stage1_oof_path: str | Path,
    lstm_cv_agg: pd.DataFrame,
    lstm_oof_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Stage 1 tabular benchmarks and Stage 2A LSTM on identical FD001 slices."""
    s1_cv = pd.read_csv(stage1_cv_path)
    s1_oof = pd.read_csv(stage1_oof_path)

    cv_slices = ["rul_le_145", "rul_le_50", "rul_le_125", "rul_gt_125", "all_rows"]
    s1_cv_sub = s1_cv[
        s1_cv["slice"].isin(cv_slices)
        & s1_cv["model"].isin(["xgboost", "lightgbm", "random_forest", "ridge"])
    ].copy()
    s1_cv_sub["eval_source"] = "stage1_cv5"

    lstm_cv_sub = lstm_cv_agg[lstm_cv_agg["slice"].isin(cv_slices)].copy()
    lstm_cv_sub["eval_source"] = "stage2a_cv5"

    s1_oof_sub = s1_oof[
        (s1_oof["eval_unit"] == "per_engine_truncated_100")
        & s1_oof["model"].isin(["xgboost", "lightgbm", "random_forest", "ridge"])
    ].copy()
    s1_oof_sub = s1_oof_sub.rename(columns={"eval_unit": "slice"})
    s1_oof_sub["eval_source"] = "stage1_oof_100"

    lstm_oof_sub = lstm_oof_agg[lstm_oof_agg["eval_unit"] == "per_engine_truncated_100"].copy()
    lstm_oof_sub = lstm_oof_sub.rename(columns={"eval_unit": "slice"})
    lstm_oof_sub["eval_source"] = "stage2a_oof_100"

    common_cols = [
        "eval_source",
        "slice",
        "rul_cap",
        "model",
        "feature_mode",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "nasa_score_mean_mean",
        "nasa_score_total_mean",
        "mean_bias_mean",
        "late_prediction_rate_mean",
    ]
    combined = pd.concat(
        [
            s1_cv_sub[common_cols],
            lstm_cv_sub[common_cols],
            s1_oof_sub[common_cols],
            lstm_oof_sub[common_cols],
        ],
        ignore_index=True,
    )
    return combined.sort_values(["slice", "rul_cap", "rmse_mean"]).reset_index(drop=True)


def _plot_stage1_vs_stage2a(comparison_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Compare LSTM sequence modes vs Stage 1 tree & Ridge benchmarks on FD001."""
    sub_145 = comparison_df[comparison_df["slice"] == "rul_le_145"].copy()
    sub_oof = comparison_df[comparison_df["slice"] == "per_engine_truncated_100"].copy()
    for frame in (sub_145, sub_oof):
        frame["label"] = (
            frame["model"]
            + " ("
            + frame["feature_mode"].str.replace("causal_temporal", "causal_tab")
            + ")"
        )

    order = (
        sub_oof[sub_oof["rul_cap"] == "cap_125"]
        .sort_values("rmse_mean")["label"]
        .tolist()
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), sharey=True)
    panels = [
        (axes[0, 0], sub_oof, "rmse_mean", "Pooled OOF Truncated (N=100, 5 Draws): RMSE"),
        (axes[0, 1], sub_oof, "nasa_score_mean_mean", "Pooled OOF Truncated (N=100): Mean PHM08 Score"),
        (axes[1, 0], sub_145, "rmse_mean", "5-Fold CV Trajectory (RUL <= 145): RMSE"),
        (axes[1, 1], sub_145, "nasa_score_mean_mean", "5-Fold CV Trajectory (RUL <= 145): Mean PHM08 Score"),
    ]
    for ax, frame, col, title in panels:
        sns.barplot(
            data=frame,
            y="label",
            x=col,
            hue="rul_cap",
            order=order,
            palette={"cap_125": "#1f77b4", "uncapped": "#ff7f0e"},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_ylabel("")
        ax.set_xlabel("")
        if ax != axes[0, 1]:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        else:
            ax.legend(title="Target Cap", loc="lower right")

    # Log x-scale on PHM08 panels because uncapped models spike nonlinearly.
    axes[0, 1].set_xscale("log")
    axes[1, 1].set_xscale("log")
    fig.suptitle("Stage 2A: Causal PyTorch LSTM vs. Stage 1 Tabular Benchmarks (FD001)", y=1.01)
    fig.tight_layout()
    out = fig_dir / "01_stage2a_lstm_vs_stage1_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_lstm_residuals(
    y_true: np.ndarray,
    preds_by_name: dict[str, np.ndarray],
    fig_dir: Path,
) -> Path:
    """Plot predicted-vs-true and residual curves for seq_raw & seq_baselined LSTM."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = {
        "lstm (seq_raw, cap_125)": "#2ca02c",
        "lstm (seq_baselined, cap_125)": "#1f77b4",
        "lstm (seq_baselined, uncapped)": "#ff7f0e",
    }

    for label, y_pred in preds_by_name.items():
        c = palette.get(label, "#444444")
        axes[0].scatter(y_true, y_pred, s=9, alpha=0.30, color=c, label=label)

        df_r = pd.DataFrame({"y_true": y_true, "err": y_pred - y_true})
        df_r["rul_bin"] = (df_r["y_true"] // 20) * 20
        df_r = df_r[df_r["rul_bin"] <= 260]
        grp = df_r.groupby("rul_bin").agg(mean=("err", "mean"), std=("err", "std"))
        axes[1].plot(grp.index, grp["mean"], marker="o", linewidth=1.6, color=c, label=label)
        axes[1].fill_between(grp.index, grp["mean"] - grp["std"], grp["mean"] + grp["std"], color=c, alpha=0.12)

    lim = float(max([y_true.max()] + [p.max() for p in preds_by_name.values()]))
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1.2)
    axes[0].axhline(125, color="crimson", linestyle=":", linewidth=1.1)
    axes[0].set_title("Holdout Validation: Predicted vs. Uncapped True RUL")
    axes[0].set_xlabel("True Uncapped RUL (cycles)")
    axes[0].set_ylabel("Predicted RUL (cycles)")
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].axvline(125, color="crimson", linestyle=":", linewidth=1.1)
    axes[1].invert_xaxis()
    axes[1].set_title("Mean Error ± 1 SD Across Lifecycle")
    axes[1].set_xlabel("True Uncapped RUL (decreasing toward failure ->)")
    axes[1].set_ylabel("Residual Error (Pred - True; >0 = Late)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Stage 2A LSTM: Sequence Formulation & RUL Capping Sensitivity (FD001 Holdout)", y=1.02)
    fig.tight_layout()
    out = fig_dir / "02_lstm_cap125_vs_uncapped_residuals.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_lstm_trajectories(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    preds_by_name: dict[str, np.ndarray],
    fig_dir: Path,
) -> Path:
    """Visualize cycle-by-cycle LSTM trajectory predictions on 4 diverse FD001 engines."""
    work = pd.DataFrame({"unit_id": val_df["unit_id"].to_numpy(), "cycle": val_df["cycle"].to_numpy(), "y_true": y_true})
    for label, p in preds_by_name.items():
        work[label] = p

    lengths = work.groupby("unit_id")["cycle"].max().sort_values()
    n = len(lengths)
    chosen_units = [int(lengths.index[0]), int(lengths.index[n // 3]), int(lengths.index[(2 * n) // 3]), int(lengths.index[-1])]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, uid in zip(axes.flat, chosen_units):
        sub = work[work["unit_id"] == uid].sort_values("cycle")
        ax.plot(sub["cycle"], sub["y_true"], "k--", linewidth=1.6, label="True Uncapped RUL")
        for (label, _), col in zip(preds_by_name.items(), colors):
            ax.plot(sub["cycle"], sub[label], color=col, linewidth=1.6, alpha=0.9, label=label)
        ax.set_title(f"Holdout Engine unit_id={uid} (Failure Cycle={int(sub['cycle'].max())})")
        ax.set_xlabel("Operating Cycle")
        ax.set_ylabel("RUL (cycles)")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Cycle-by-Cycle LSTM Predictions on Representative FD001 Holdout Engines", y=1.01)
    fig.tight_layout()
    out = fig_dir / "03_lstm_validation_trajectories.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def run_stage2a_fd001_lstm(config_path: str | Path = "configs/stage2a_fd001_lstm.yaml") -> dict[str, Any]:
    """Execute Stage 2A sequential LSTM benchmark on FD001 using Stage 1 splits."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    subset = exp_cfg["subset"]
    raw_dir = exp_cfg["raw_dir"]

    verify_raw_manifest(raw_dir, "data/manifests/raw_checksums.json")
    train_full, _, _ = load_subset(subset, raw_dir=raw_dir)
    split_manifest = json.loads(Path(exp_cfg["split_manifest"]).read_text(encoding="utf-8"))

    seeds: list[int] = list(map(int, exp_cfg["seeds"]))
    seq_modes: list[str] = list(cfg["features"]["sequence_modes"])
    rul_caps: list[int | None] = cfg["targets"]["rul_caps"]

    # 1. Holdout validation across sequence modes, RUL caps, and seeds [42, 101, 202].
    holdout_train = _subset_by_units(train_full, split_manifest["holdout"]["train_units"])
    holdout_val = _subset_by_units(train_full, split_manifest["holdout"]["val_units"])
    assert_engine_disjoint(holdout_train["unit_id"].unique(), holdout_val["unit_id"].unique())

    holdout_records: list[dict[str, Any]] = []
    holdout_preds_seed0: dict[tuple[str, str], np.ndarray] = {}
    holdout_diag_rows: list[dict[str, Any]] = []

    for seq_mode in seq_modes:
        for rul_cap in rul_caps:
            cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
            for seed in seeds:
                print(f"[Stage 2A Holdout] mode={seq_mode} cap={cap_label} seed={seed}...", flush=True)
                rec, y_pred, reg = _fit_and_eval_lstm(
                    holdout_train,
                    holdout_val,
                    sequence_mode=seq_mode,
                    rul_cap=rul_cap,
                    seed=seed,
                    cfg=cfg,
                )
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
                if seed == seeds[0]:
                    holdout_preds_seed0[(seq_mode, cap_label)] = y_pred

    holdout_df = _flatten_records(holdout_records, split_tag="holdout")
    holdout_agg = (
        holdout_df.groupby(["feature_mode", "rul_cap", "model", "slice"], as_index=False)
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
    )

    # 2. 5-Fold Engine-Disjoint CV (seed=42 across all 100 engines) + OOF pool.
    cv_records: list[dict[str, Any]] = []
    cv_diag_rows: list[dict[str, Any]] = []
    oof_preds: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    cv_seed = seeds[0]

    for fold_name, fold_units in split_manifest["cv_folds"].items():
        f_train = _subset_by_units(train_full, fold_units["train_units"])
        f_val = _subset_by_units(train_full, fold_units["val_units"])
        assert_engine_disjoint(f_train["unit_id"].unique(), f_val["unit_id"].unique())
        y_val_uncap = add_training_rul(f_val, cap=None)["rul"].to_numpy(dtype=np.float64)

        for seq_mode in seq_modes:
            for rul_cap in rul_caps:
                cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
                print(f"[Stage 2A CV] {fold_name} mode={seq_mode} cap={cap_label}...", flush=True)
                rec, y_pred_cv, _ = _fit_and_eval_lstm(
                    f_train,
                    f_val,
                    sequence_mode=seq_mode,
                    rul_cap=rul_cap,
                    seed=cv_seed,
                    cfg=cfg,
                )
                rec["fold"] = fold_name
                cv_records.append(rec)
                cv_diag_rows.append(
                    {
                        "split": "cv5",
                        "fold": fold_name,
                        "feature_mode": seq_mode,
                        "rul_cap": cap_label,
                        "seed": cv_seed,
                        "train_seconds": rec["train_seconds"],
                        **rec["diagnostics"],
                    }
                )
                oof_preds.setdefault((seq_mode, cap_label, cfg["model"]["name"]), []).append(
                    pd.DataFrame(
                        {
                            "unit_id": f_val["unit_id"].to_numpy(),
                            "cycle": f_val["cycle"].to_numpy(),
                            "y_true": y_val_uncap,
                            "y_pred": y_pred_cv,
                        }
                    )
                )

    cv_df = _flatten_records(cv_records, split_tag="cv5")
    cv_agg = (
        cv_df.groupby(["feature_mode", "rul_cap", "model", "slice"], as_index=False)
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
    )

    # 3. Pooled N=100 OOF Per-Engine Truncation Evaluation across identical Stage 1 draws.
    trunc_seeds: list[int] = list(map(int, cfg["evaluation"]["truncation_seeds"]))
    early_d = float(cfg["evaluation"]["early_denom"])
    late_d = float(cfg["evaluation"]["late_denom"])
    max_rul_test = int(cfg["targets"]["test_range_rul_threshold"])

    oof_rows: list[dict[str, Any]] = []
    for (feature_mode, cap_label, model_name), parts in oof_preds.items():
        oof_df = pd.concat(parts, ignore_index=True).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        y_t = oof_df["y_true"].to_numpy()
        y_p = oof_df["y_pred"].to_numpy()
        for t_seed in trunc_seeds:
            t_idx = select_truncated_engine_indices(oof_df, y_t, max_rul=max_rul_test, seed=t_seed)
            m = evaluate_predictions(y_t[t_idx], y_p[t_idx], early_denom=early_d, late_denom=late_d)
            oof_rows.append(
                {
                    "eval_unit": "per_engine_truncated_100",
                    "trunc_seed": t_seed,
                    "feature_mode": feature_mode,
                    "rul_cap": cap_label,
                    "model": model_name,
                    **m,
                }
            )
        term_idx = select_terminal_cycle_indices(oof_df)
        m_term = evaluate_predictions(y_t[term_idx], y_p[term_idx], early_denom=early_d, late_denom=late_d)
        oof_rows.append(
            {
                "eval_unit": "per_engine_terminal_t_max_100",
                "trunc_seed": 0,
                "feature_mode": feature_mode,
                "rul_cap": cap_label,
                "model": model_name,
                **m_term,
            }
        )

    oof_per_engine_df = pd.DataFrame(oof_rows)
    oof_per_engine_agg = (
        oof_per_engine_df.groupby(["eval_unit", "feature_mode", "rul_cap", "model"], as_index=False)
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
    )

    # 4. Lifecycle error breakdown on holdout (seed=42).
    y_val_uncap_holdout = add_training_rul(holdout_val, cap=None)["rul"].to_numpy(dtype=np.float64)
    preds_for_errors = {
        "lstm (seq_raw, cap_125)": holdout_preds_seed0[("seq_raw", "cap_125")],
        "lstm (seq_baselined, cap_125)": holdout_preds_seed0[("seq_baselined", "cap_125")],
        "lstm (seq_baselined, uncapped)": holdout_preds_seed0[("seq_baselined", "uncapped")],
        "lstm (seq_raw, uncapped)": holdout_preds_seed0[("seq_raw", "uncapped")],
    }
    bucket_err_df, engine_err_df = _compute_lifecycle_error_breakdown(
        holdout_val,
        y_val_uncap_holdout,
        preds_for_errors,
        early_denom=early_d,
        late_denom=late_d,
    )

    # 5. Stage 1 vs Stage 2A comparison table & figures.
    comparison_df = _build_stage1_vs_stage2a_table(
        exp_cfg["stage1_cv5_summary"],
        exp_cfg["stage1_oof_summary"],
        cv_agg,
        oof_per_engine_agg,
    )

    out_dir = Path("experiments/stage2a")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("reports/figures/stage2a")
    fig_dir.mkdir(parents=True, exist_ok=True)

    holdout_df.to_csv(out_dir / "fd001_lstm_holdout_metrics.csv", index=False)
    holdout_agg.to_csv(out_dir / "fd001_lstm_holdout_summary.csv", index=False)
    cv_df.to_csv(out_dir / "fd001_lstm_cv5_metrics.csv", index=False)
    cv_agg.to_csv(out_dir / "fd001_lstm_cv5_summary.csv", index=False)
    oof_per_engine_df.to_csv(out_dir / "fd001_lstm_oof_per_engine_draws.csv", index=False)
    oof_per_engine_agg.to_csv(out_dir / "fd001_lstm_oof_per_engine_summary.csv", index=False)
    bucket_err_df.to_csv(out_dir / "fd001_lstm_error_by_lifecycle_bucket.csv", index=False)
    engine_err_df.to_csv(out_dir / "fd001_lstm_error_by_engine.csv", index=False)
    pd.DataFrame(holdout_diag_rows + cv_diag_rows).to_csv(out_dir / "fd001_lstm_training_diagnostics.csv", index=False)
    comparison_df.to_csv(out_dir / "fd001_stage1_vs_stage2a_comparison.csv", index=False)

    # Append stage2a_cv5 rows to experiments/registry.csv idempotently while preserving stage1_cv5.
    test_slice_name = f"rul_le_{max_rul_test}"
    reg_new = cv_agg[cv_agg["slice"].isin(["all_rows", "rul_le_125", "rul_gt_125", test_slice_name, "per_engine_truncated"])].copy()
    reg_new.insert(0, "stage", "stage2a_cv5")
    reg_new.insert(1, "subset", subset)
    reg_path = Path("experiments/registry.csv")
    if reg_path.exists():
        reg_existing = pd.read_csv(reg_path)
        reg_existing = reg_existing[reg_existing["stage"] != "stage2a_cv5"]
        reg_merged = pd.concat([reg_existing, reg_new], ignore_index=True)
    else:
        reg_merged = reg_new
    reg_merged.to_csv(reg_path, index=False)

    plot_preds = {
        "lstm (seq_raw, cap_125)": holdout_preds_seed0[("seq_raw", "cap_125")],
        "lstm (seq_baselined, cap_125)": holdout_preds_seed0[("seq_baselined", "cap_125")],
        "lstm (seq_baselined, uncapped)": holdout_preds_seed0[("seq_baselined", "uncapped")],
    }
    figs = [
        _plot_stage1_vs_stage2a(comparison_df, fig_dir),
        _plot_lstm_residuals(y_val_uncap_holdout, plot_preds, fig_dir),
        _plot_lstm_trajectories(holdout_val, y_val_uncap_holdout, plot_preds, fig_dir),
    ]

    best_lstm_oof = (
        oof_per_engine_agg[oof_per_engine_agg["eval_unit"] == "per_engine_truncated_100"]
        .sort_values("rmse_mean")
        .iloc[0]
        .to_dict()
    )
    best_lstm_cv = (
        cv_agg[cv_agg["slice"] == test_slice_name]
        .sort_values("rmse_mean")
        .iloc[0]
        .to_dict()
    )

    summary = {
        "subset": subset,
        "config": cfg,
        "best_lstm_oof_truncated_100": best_lstm_oof,
        "best_lstm_cv_test_range": best_lstm_cv,
        "oof_per_engine_summary": oof_per_engine_agg.to_dict(orient="records"),
        "cv_summary": cv_agg.to_dict(orient="records"),
        "holdout_summary": holdout_agg.to_dict(orient="records"),
        "training_diagnostics_mean": (
            pd.DataFrame(cv_diag_rows)
            .groupby(["feature_mode", "rul_cap"], as_index=False)[
                ["epochs_run", "best_epoch", "inner_es_rmse", "n_parameters", "train_seconds"]
            ]
            .mean()
            .to_dict(orient="records")
        ),
        "figures": [str(p.as_posix()) for p in figs],
    }
    (out_dir / "fd001_stage2a_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    return summary
