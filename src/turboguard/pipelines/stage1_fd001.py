"""Stage 1 FD001 benchmarking pipeline: baselines, tree ensembles, error analysis, and SHAP."""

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
import shap
import yaml

from turboguard.data.ingest import load_subset, verify_raw_manifest
from turboguard.data.rul import add_training_rul
from turboguard.data.splits import assert_engine_disjoint
from turboguard.evaluation.metrics import evaluate_predictions
from turboguard.explain.shap_analysis import (
    compute_tree_shap,
    extract_local_case_explanation,
    summarize_shap_attributions,
)
from turboguard.features.preprocessing import FoldPreprocessor
from turboguard.models.registry import build_model

sns.set_theme(style="whitegrid", context="notebook")

TREE_MODELS = {"random_forest", "xgboost", "lightgbm"}


def _subset_by_units(df: pd.DataFrame, units: list[int]) -> pd.DataFrame:
    unit_set = set(units)
    return df[df["unit_id"].isin(unit_set)].copy().reset_index(drop=True)


def select_truncated_engine_indices(
    val_df: pd.DataFrame,
    y_true_uncapped: np.ndarray,
    min_cycle: int = 31,
    min_rul: int = 7,
    max_rul: int = 145,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically sample one final-observed-cycle cutoff per engine.

    Mimics C-MAPSS test truncation (min observed cycle >= 31, true RUL in [7, 145])
    while returning positional indices into `val_df`.
    """
    rng = np.random.default_rng(seed)
    work = pd.DataFrame(
        {
            "pos": np.arange(len(val_df), dtype=np.int64),
            "unit_id": val_df["unit_id"].to_numpy(),
            "cycle": val_df["cycle"].to_numpy(),
            "rul": y_true_uncapped,
        }
    )
    selected: list[int] = []
    for _, grp in work.groupby("unit_id", sort=True):
        eligible = grp[
            (grp["cycle"] >= min_cycle)
            & (grp["rul"] >= min_rul)
            & (grp["rul"] <= max_rul)
        ]
        if eligible.empty:
            eligible = grp[grp["cycle"] >= min_cycle]
        if eligible.empty:
            eligible = grp
        chosen_pos = int(rng.choice(eligible["pos"].to_numpy()))
        selected.append(chosen_pos)
    return np.asarray(selected, dtype=np.int64)


def select_terminal_cycle_indices(val_df: pd.DataFrame) -> np.ndarray:
    """Return positional indices of each engine's final failure cycle (T_max)."""
    work = pd.DataFrame(
        {
            "pos": np.arange(len(val_df), dtype=np.int64),
            "unit_id": val_df["unit_id"].to_numpy(),
            "cycle": val_df["cycle"].to_numpy(),
        }
    )
    idx = work.sort_values(["unit_id", "cycle"]).groupby("unit_id")["pos"].last()
    return idx.to_numpy(dtype=np.int64)


def _evaluate_slices(
    val_df: pd.DataFrame,
    y_true_uncapped: np.ndarray,
    y_pred: np.ndarray,
    early_denom: float,
    late_denom: float,
    test_range_threshold: int = 145,
    truncation_seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate all-cycle, <=125 vs >125, and per-engine final-cycle slices."""
    trunc_idx = select_truncated_engine_indices(
        val_df, y_true_uncapped, max_rul=test_range_threshold, seed=truncation_seed
    )
    term_idx = select_terminal_cycle_indices(val_df)

    mask_slices = {
        "all_rows": np.ones(len(y_true_uncapped), dtype=bool),
        "rul_le_125": y_true_uncapped <= 125,
        "rul_gt_125": y_true_uncapped > 125,
        f"rul_le_{test_range_threshold}": y_true_uncapped <= test_range_threshold,
        "rul_le_50": y_true_uncapped <= 50,
    }
    results: dict[str, dict[str, float]] = {}
    for slice_name, mask in mask_slices.items():
        if not np.any(mask):
            continue
        results[slice_name] = evaluate_predictions(
            y_true_uncapped[mask],
            y_pred[mask],
            early_denom=early_denom,
            late_denom=late_denom,
        )

    results["per_engine_truncated"] = evaluate_predictions(
        y_true_uncapped[trunc_idx],
        y_pred[trunc_idx],
        early_denom=early_denom,
        late_denom=late_denom,
    )
    results["per_engine_terminal_t_max"] = evaluate_predictions(
        y_true_uncapped[term_idx],
        y_pred[term_idx],
        early_denom=early_denom,
        late_denom=late_denom,
    )
    return results


def _prepare_split_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_mode: str,
    cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[FoldPreprocessor, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Fit FoldPreprocessor once per split/feature_mode and return cached matrices."""
    assert_engine_disjoint(train_df["unit_id"].unique(), val_df["unit_id"].unique())
    feat_cfg = cfg["features"]
    preprocessor = FoldPreprocessor(
        feature_mode=feature_mode,
        rolling_windows=tuple(feat_cfg["rolling_windows"]),
        init_baseline_cycles=int(feat_cfg["init_baseline_cycles"]),
        include_cycle=bool(feat_cfg["include_cycle"]),
        std_threshold=float(feat_cfg["std_threshold"]),
        use_regime_normalization=bool(feat_cfg["use_regime_normalization"]),
        scale_features=bool(feat_cfg["scale_features"]),
        seed=seed,
    )
    x_train = preprocessor.fit_transform(train_df)
    x_val = preprocessor.transform(val_df)
    y_train_cap = add_training_rul(train_df, cap=125)["rul"].to_numpy(dtype=np.float64)
    y_train_uncap = add_training_rul(train_df, cap=None)["rul"].to_numpy(dtype=np.float64)
    # Condition 4: ALWAYS evaluate predictions against identical uncapped ground-truth RUL.
    y_val_uncapped = add_training_rul(val_df, cap=None)["rul"].to_numpy(dtype=np.float64)
    return preprocessor, x_train, x_val, y_train_cap, y_train_uncap, y_val_uncapped


def _fit_and_eval_prepared(
    val_df: pd.DataFrame,
    preprocessor: FoldPreprocessor,
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_train: np.ndarray,
    y_val_uncapped: np.ndarray,
    feature_mode: str,
    rul_cap: int | None,
    model_name: str,
    model_spec: dict[str, Any],
    seed: int,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, Any]:
    """Fit a single model on cached training features and evaluate on uncapped validation truth."""
    eval_cfg = cfg["evaluation"]
    model = build_model(model_name, model_spec, seed=seed)
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - t0

    y_pred = np.clip(model.predict(x_val), a_min=0.0, a_max=None)
    slice_metrics = _evaluate_slices(
        val_df,
        y_val_uncapped,
        y_pred,
        early_denom=float(eval_cfg["early_denom"]),
        late_denom=float(eval_cfg["late_denom"]),
        test_range_threshold=int(cfg["targets"]["test_range_rul_threshold"]),
        truncation_seed=int(cfg["experiment"]["seeds"][0]),
    )
    record = {
        "feature_mode": feature_mode,
        "rul_cap": "uncapped" if rul_cap is None else f"cap_{rul_cap}",
        "model": model_name,
        "seed": seed,
        "n_features": len(preprocessor.feature_names_),
        "dropped_sensors": ",".join(preprocessor.dropped_sensors_),
        "train_seconds": float(train_seconds),
        "metrics_by_slice": slice_metrics,
    }
    return record, y_pred, model


def _flatten_records(records: list[dict[str, Any]], split_tag: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        for slice_name, metrics in rec["metrics_by_slice"].items():
            row = {
                "split": split_tag,
                "fold": rec.get("fold", "holdout"),
                "feature_mode": rec["feature_mode"],
                "rul_cap": rec["rul_cap"],
                "model": rec["model"],
                "seed": rec["seed"],
                "slice": slice_name,
                "n_features": rec["n_features"],
                "train_seconds": rec["train_seconds"],
                **metrics,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def _compute_lifecycle_error_breakdown(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    preds_by_label: dict[str, np.ndarray],
    early_denom: float,
    late_denom: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Break down validation error by RUL lifecycle bucket and per validation engine."""
    bins = [-0.1, 30.0, 60.0, 100.0, 125.0, 145.0, 1000.0]
    labels = [
        "0-30 (Critical)",
        "31-60 (Late)",
        "61-100 (Mid)",
        "101-125 (Cap-Boundary)",
        "126-145 (High-RUL TestRange)",
        ">145 (High-RUL Early)",
    ]
    bucket_col = pd.cut(y_true, bins=bins, labels=labels)

    bucket_rows: list[dict[str, Any]] = []
    engine_rows: list[dict[str, Any]] = []

    for label, y_pred in preds_by_label.items():
        for b in labels:
            mask = np.asarray(bucket_col == b, dtype=bool)
            if not np.any(mask):
                continue
            m = evaluate_predictions(y_true[mask], y_pred[mask], early_denom=early_denom, late_denom=late_denom)
            bucket_rows.append({"config": label, "rul_bucket": b, **m})

        # Per-engine summary on test-matched window (RUL <= 145) and full trajectory.
        eval_df = pd.DataFrame(
            {"unit_id": val_df["unit_id"].to_numpy(), "cycle": val_df["cycle"].to_numpy(), "y_true": y_true, "y_pred": y_pred}
        )
        for uid, grp in eval_df.groupby("unit_id"):
            m_full = evaluate_predictions(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy(), early_denom, late_denom)
            sub = grp[grp["y_true"] <= 145]
            m_145 = evaluate_predictions(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), early_denom, late_denom)
            engine_rows.append(
                {
                    "config": label,
                    "unit_id": int(uid),
                    "total_cycles": int(grp["cycle"].max()),
                    "rmse_all": m_full["rmse"],
                    "mae_all": m_full["mae"],
                    "rmse_le_145": m_145["rmse"],
                    "mae_le_145": m_145["mae"],
                    "bias_le_145": m_145["mean_bias"],
                    "nasa_mean_le_145": m_145["nasa_score_mean"],
                }
            )

    return pd.DataFrame(bucket_rows), pd.DataFrame(engine_rows)


def _plot_model_comparison(cv_agg: pd.DataFrame, fig_dir: Path) -> Path:
    sub = cv_agg[cv_agg["slice"] == "rul_le_145"].copy()
    sub["label"] = sub["model"] + "\n(" + sub["feature_mode"].str.replace("causal_temporal", "causal") + ")"
    order = (
        sub[sub["rul_cap"] == "cap_125"]
        .sort_values("rmse_mean")["label"]
        .tolist()
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), sharey=True)
    metrics_cfg = [
        ("mae_mean", "MAE (cycles, lower=better)"),
        ("rmse_mean", "RMSE (cycles, lower=better)"),
        ("nasa_score_mean_mean", "Mean PHM08 Score (lower=better)"),
    ]
    for ax, (col, title) in zip(axes, metrics_cfg):
        sns.barplot(
            data=sub,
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
        if ax != axes[2]:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        else:
            ax.legend(title="Training Target", loc="upper right")

    fig.suptitle("FD001 5-Fold Engine-Disjoint CV Comparison (Evaluated on Uncapped RUL <= 145)", y=1.02)
    fig.tight_layout()
    out = fig_dir / "01_model_comparison_fd001.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_capped_vs_uncapped_residuals(
    y_true: np.ndarray,
    pred_cap: np.ndarray,
    pred_uncap: np.ndarray,
    best_cap_name: str,
    best_uncap_name: str,
    fig_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Scatter: predicted vs true
    axes[0].scatter(y_true, pred_uncap, s=10, alpha=0.35, color="#ff7f0e", label=f"{best_uncap_name} (uncapped)")
    axes[0].scatter(y_true, pred_cap, s=10, alpha=0.35, color="#1f77b4", label=f"{best_cap_name} (cap=125)")
    lim = float(max(y_true.max(), pred_uncap.max()))
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal y_pred = y_true")
    axes[0].axhline(125, color="crimson", linestyle=":", linewidth=1.1, label="Cap = 125")
    axes[0].set_title("Holdout Validation: Predicted vs. Uncapped True RUL")
    axes[0].set_xlabel("True Uncapped RUL (cycles)")
    axes[0].set_ylabel("Predicted RUL (cycles)")
    axes[0].legend(fontsize=8)

    # Binned residual mean +/- std vs True RUL
    df_res = pd.DataFrame(
        {
            "y_true": y_true,
            "err_cap": pred_cap - y_true,
            "err_uncap": pred_uncap - y_true,
        }
    )
    df_res["rul_bin"] = (df_res["y_true"] // 20) * 20
    df_res = df_res[df_res["rul_bin"] <= 260]
    grp = df_res.groupby("rul_bin").agg(
        cap_mean=("err_cap", "mean"),
        cap_std=("err_cap", "std"),
        uncap_mean=("err_uncap", "mean"),
        uncap_std=("err_uncap", "std"),
    )
    axes[1].plot(grp.index, grp["cap_mean"], marker="o", color="#1f77b4", label=f"{best_cap_name} (cap=125)")
    axes[1].fill_between(grp.index, grp["cap_mean"] - grp["cap_std"], grp["cap_mean"] + grp["cap_std"], color="#1f77b4", alpha=0.18)
    axes[1].plot(grp.index, grp["uncap_mean"], marker="s", color="#ff7f0e", label=f"{best_uncap_name} (uncapped)")
    axes[1].fill_between(grp.index, grp["uncap_mean"] - grp["uncap_std"], grp["uncap_mean"] + grp["uncap_std"], color="#ff7f0e", alpha=0.18)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].axvline(125, color="crimson", linestyle=":", linewidth=1.1)
    axes[1].invert_xaxis()
    axes[1].set_title("Prediction Error (Pred - True) Across Lifecycle")
    axes[1].set_xlabel("True Uncapped RUL (decreasing toward failure ->)")
    axes[1].set_ylabel("Residual Error (cycles; >0 = late prediction)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Fair Comparison: Capped (125) vs. Uncapped Targets on FD001 Holdout", y=1.02)
    fig.tight_layout()
    out = fig_dir / "02_capped_vs_uncapped_residuals.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_validation_trajectories(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_cap: np.ndarray,
    pred_uncap: np.ndarray,
    best_cap_label: str,
    best_uncap_label: str,
    fig_dir: Path,
) -> Path:
    work = pd.DataFrame(
        {
            "unit_id": val_df["unit_id"].to_numpy(),
            "cycle": val_df["cycle"].to_numpy(),
            "y_true": y_true,
            "pred_cap": pred_cap,
            "pred_uncap": pred_uncap,
        }
    )
    lengths = work.groupby("unit_id")["cycle"].max().sort_values()
    # Select 4 diverse holdout engines spanning shortest, lower-mid, upper-mid, longest.
    n = len(lengths)
    chosen_units = [
        int(lengths.index[0]),
        int(lengths.index[n // 3]),
        int(lengths.index[(2 * n) // 3]),
        int(lengths.index[-1]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, uid in zip(axes.flat, chosen_units):
        sub = work[work["unit_id"] == uid].sort_values("cycle")
        ax.plot(sub["cycle"], sub["y_true"], "k--", linewidth=1.6, label="True Uncapped RUL")
        ax.plot(sub["cycle"], sub["pred_uncap"], color="#ff7f0e", linewidth=1.6, alpha=0.9, label=best_uncap_label)
        ax.plot(sub["cycle"], sub["pred_cap"], color="#1f77b4", linewidth=1.8, alpha=0.9, label=best_cap_label)
        ax.set_title(f"Holdout Engine unit_id={uid} (Failure Cycle={int(sub['cycle'].max())})")
        ax.set_xlabel("Operating Cycle")
        ax.set_ylabel("RUL (cycles)")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Cycle-by-Cycle RUL Predictions on Representative FD001 Validation Engines", y=1.01)
    fig.tight_layout()
    out = fig_dir / "03_validation_trajectory_predictions.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_shap_beeswarm(
    x_eval: pd.DataFrame,
    shap_values: np.ndarray,
    model_title: str,
    fig_dir: Path,
) -> Path:
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, x_eval, max_display=15, show=False)
    plt.title(f"SHAP Feature Impact on FD001 Holdout Validation ({model_title})")
    plt.tight_layout()
    out = fig_dir / "04_shap_summary_beeswarm.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    return out


def _plot_shap_sensor_and_transform(
    shap_summaries: dict[str, dict[str, Any]],
    fig_dir: Path,
) -> Path:
    sensor_rows = []
    transform_rows = []
    for m_label, summ in shap_summaries.items():
        for r in summ["by_physical_sensor"][:12]:
            sensor_rows.append({"Model": m_label, "Physical Signal": r["physical_group"], "Share (%)": r["share_pct"]})
        for r in summ["by_transform_type"]:
            transform_rows.append({"Model": m_label, "Feature Family": r["transform_type"], "Share (%)": r["share_pct"]})

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6))
    s_df = pd.DataFrame(sensor_rows)
    s_order = s_df.groupby("Physical Signal")["Share (%)"].mean().sort_values(ascending=False).index.tolist()
    sns.barplot(data=s_df, y="Physical Signal", x="Share (%)", hue="Model", order=s_order, ax=axes[0])
    axes[0].set_title("Aggregated |SHAP| Share by Physical Sensor / Cycle")

    t_df = pd.DataFrame(transform_rows)
    t_order = t_df.groupby("Feature Family")["Share (%)"].mean().sort_values(ascending=False).index.tolist()
    sns.barplot(data=t_df, y="Feature Family", x="Share (%)", hue="Model", order=t_order, ax=axes[1])
    axes[1].set_title("Aggregated |SHAP| Share by Temporal Transform Family")

    fig.suptitle("SHAP Attribution Breakdown Across Top FD001 Tree Models", y=1.01)
    fig.tight_layout()
    out = fig_dir / "05_shap_sensor_and_transform_attribution.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_error_analysis_buckets(bucket_df: pd.DataFrame, fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(data=bucket_df, x="rul_bucket", y="rmse", hue="config", ax=axes[0])
    axes[0].set_title("Holdout RMSE Across Lifecycle Buckets")
    axes[0].set_xlabel("True Uncapped RUL Bucket")
    axes[0].set_ylabel("RMSE (cycles)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=bucket_df, x="rul_bucket", y="mean_bias", hue="config", ax=axes[1])
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title("Mean Prediction Bias (Pred - True) Across Lifecycle Buckets")
    axes[1].set_xlabel("True Uncapped RUL Bucket")
    axes[1].set_ylabel("Mean Bias (>0 = Late Prediction)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("Stage 1 Error Analysis by Engine Lifecycle Stage (FD001 Holdout)", y=1.02)
    fig.tight_layout()
    out = fig_dir / "06_error_analysis_by_rul_bucket.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def run_stage1_fd001(config_path: str | Path = "configs/stage1_fd001.yaml") -> dict[str, Any]:
    """Execute Stage 1 modeling benchmark, error analysis, and SHAP on FD001."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    subset = exp_cfg["subset"]
    raw_dir = exp_cfg["raw_dir"]

    verify_raw_manifest(raw_dir, "data/manifests/raw_checksums.json")
    train_full, _, _ = load_subset(subset, raw_dir=raw_dir)
    split_manifest = json.loads(Path(exp_cfg["split_manifest"]).read_text(encoding="utf-8"))

    seeds: list[int] = list(map(int, exp_cfg["seeds"]))
    feature_modes: list[str] = list(cfg["features"]["modes"])
    rul_caps: list[int | None] = cfg["targets"]["rul_caps"]
    models_cfg: dict[str, dict[str, Any]] = cfg["models"]

    # 1. Holdout validation across all combinations and seeds.
    holdout_train = _subset_by_units(train_full, split_manifest["holdout"]["train_units"])
    holdout_val = _subset_by_units(train_full, split_manifest["holdout"]["val_units"])
    assert_engine_disjoint(holdout_train["unit_id"].unique(), holdout_val["unit_id"].unique())

    holdout_records: list[dict[str, Any]] = []
    # Keep seed=42 causal models & predictions for error analysis + SHAP.
    fitted_artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}

    for feature_mode in feature_modes:
        print(f"[Holdout] Preparing features ({feature_mode})...", flush=True)
        prep, x_tr, x_va, y_tr_cap, y_tr_uncap, y_va_uncap = _prepare_split_features(
            holdout_train, holdout_val, feature_mode=feature_mode, cfg=cfg, seed=seeds[0]
        )
        for rul_cap in rul_caps:
            cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
            y_tr = y_tr_uncap if rul_cap is None else (
                y_tr_cap if rul_cap == 125 else add_training_rul(holdout_train, cap=rul_cap)["rul"].to_numpy(dtype=np.float64)
            )
            for model_name, model_spec in models_cfg.items():
                run_seeds = [seeds[0]] if model_spec.get("deterministic", False) else seeds
                for seed in run_seeds:
                    rec, y_pred, model = _fit_and_eval_prepared(
                        holdout_val,
                        prep,
                        x_tr,
                        x_va,
                        y_tr,
                        y_va_uncap,
                        feature_mode=feature_mode,
                        rul_cap=rul_cap,
                        model_name=model_name,
                        model_spec=model_spec,
                        seed=seed,
                        cfg=cfg,
                    )
                    holdout_records.append(rec)
                    if seed == seeds[0]:
                        fitted_artifacts[(feature_mode, cap_label, model_name)] = {
                            "model": model,
                            "preprocessor": prep,
                            "x_val": x_va,
                            "y_pred": y_pred,
                            "record": rec,
                        }
        print(f"[Holdout] Finished ({feature_mode}).", flush=True)

    holdout_df = _flatten_records(holdout_records, split_tag="holdout")

    # 2. 5-Fold Engine-Disjoint Cross-Validation (seed=42 across all 100 engines).
    cv_records: list[dict[str, Any]] = []
    oof_preds: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    cv_seed = seeds[0]
    for fold_name, fold_units in split_manifest["cv_folds"].items():
        print(f"[CV] Running {fold_name}...", flush=True)
        f_train = _subset_by_units(train_full, fold_units["train_units"])
        f_val = _subset_by_units(train_full, fold_units["val_units"])
        assert_engine_disjoint(f_train["unit_id"].unique(), f_val["unit_id"].unique())

        for feature_mode in feature_modes:
            prep, x_tr, x_va, y_tr_cap, y_tr_uncap, y_va_uncap = _prepare_split_features(
                f_train, f_val, feature_mode=feature_mode, cfg=cfg, seed=cv_seed
            )
            for rul_cap in rul_caps:
                cap_label = "uncapped" if rul_cap is None else f"cap_{rul_cap}"
                y_tr = y_tr_uncap if rul_cap is None else (
                    y_tr_cap if rul_cap == 125 else add_training_rul(f_train, cap=rul_cap)["rul"].to_numpy(dtype=np.float64)
                )
                for model_name, model_spec in models_cfg.items():
                    rec, y_pred_cv, _ = _fit_and_eval_prepared(
                        f_val,
                        prep,
                        x_tr,
                        x_va,
                        y_tr,
                        y_va_uncap,
                        feature_mode=feature_mode,
                        rul_cap=rul_cap,
                        model_name=model_name,
                        model_spec=model_spec,
                        seed=cv_seed,
                        cfg=cfg,
                    )
                    rec["fold"] = fold_name
                    cv_records.append(rec)
                    oof_preds.setdefault((feature_mode, cap_label, model_name), []).append(
                        pd.DataFrame(
                            {
                                "unit_id": f_val["unit_id"].to_numpy(),
                                "cycle": f_val["cycle"].to_numpy(),
                                "y_true": y_va_uncap,
                                "y_pred": y_pred_cv,
                            }
                        )
                    )

    cv_df = _flatten_records(cv_records, split_tag="cv5")

    # Aggregate 5-fold CV and multi-seed holdout metrics objectively.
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

    # Pooled 100-engine Out-of-Fold (OOF) per-engine evaluation (mimicking C-MAPSS test scale N=100).
    trunc_seeds = [42, 101, 202, 303, 404]
    oof_rows: list[dict[str, Any]] = []
    early_d = float(cfg["evaluation"]["early_denom"])
    late_d = float(cfg["evaluation"]["late_denom"])
    max_rul_test = int(cfg["targets"]["test_range_rul_threshold"])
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

    holdout_agg = (
        holdout_df.groupby(["feature_mode", "rul_cap", "model", "slice"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            nasa_score_mean_mean=("nasa_score_mean", "mean"),
            nasa_score_total_mean=("nasa_score_total", "mean"),
            mean_bias_mean=("mean_bias", "mean"),
            late_prediction_rate_mean=("late_prediction_rate", "mean"),
        )
        .sort_values(["slice", "rul_cap", "rmse_mean"])
    )

    # Identify best capped and uncapped models objectively by 5-fold CV RMSE on test-matched window (RUL <= 145).
    test_slice_name = f"rul_le_{cfg['targets']['test_range_rul_threshold']}"
    cv_test_slice = cv_agg[cv_agg["slice"] == test_slice_name]
    best_cap_row = cv_test_slice[cv_test_slice["rul_cap"] == "cap_125"].sort_values("rmse_mean").iloc[0]
    best_uncap_row = cv_test_slice[cv_test_slice["rul_cap"] == "uncapped"].sort_values("rmse_mean").iloc[0]

    # Rank tree models objectively under causal_temporal + cap_125 for SHAP comparison.
    tree_ranking = (
        cv_test_slice[
            (cv_test_slice["feature_mode"] == "causal_temporal")
            & (cv_test_slice["rul_cap"] == "cap_125")
            & (cv_test_slice["model"].isin(TREE_MODELS))
        ]
        .sort_values("rmse_mean")["model"]
        .tolist()
    )
    top_tree = tree_ranking[0]
    second_tree = tree_ranking[1]

    # 3. Error Analysis on Holdout (seed=42) comparing best capped, best uncapped, and Ridge baseline.
    y_val_uncapped = add_training_rul(holdout_val, cap=None)["rul"].to_numpy(dtype=np.float64)
    best_cap_key = (best_cap_row["feature_mode"], "cap_125", best_cap_row["model"])
    best_uncap_key = (best_uncap_row["feature_mode"], "uncapped", best_uncap_row["model"])
    ridge_key = ("causal_temporal", "cap_125", "ridge")

    preds_for_errors = {
        f"{best_cap_row['model']} ({best_cap_row['feature_mode']}, cap_125)": fitted_artifacts[best_cap_key]["y_pred"],
        f"{best_uncap_row['model']} ({best_uncap_row['feature_mode']}, uncapped)": fitted_artifacts[best_uncap_key]["y_pred"],
        "ridge (causal_temporal, cap_125)": fitted_artifacts[ridge_key]["y_pred"],
    }
    bucket_err_df, engine_err_df = _compute_lifecycle_error_breakdown(
        holdout_val,
        y_val_uncapped,
        preds_for_errors,
        early_denom=float(cfg["evaluation"]["early_denom"]),
        late_denom=float(cfg["evaluation"]["late_denom"]),
    )

    # 4. SHAP Explainability on top-2 tree models (causal_temporal, cap_125) on holdout validation rows.
    print(f"[SHAP] Computing TreeExplainer for top-2 tree models: {top_tree}, {second_tree}...", flush=True)
    shap_summaries: dict[str, dict[str, Any]] = {}
    top_tree_eval: tuple[pd.DataFrame, np.ndarray, float] | None = None
    for idx, tree_name in enumerate([top_tree, second_tree]):
        art = fitted_artifacts[("causal_temporal", "cap_125", tree_name)]
        # Use 250 validation samples for deep RandomForest TreeExplainer speed; full holdout for GBDT.
        max_n = 250 if tree_name == "random_forest" else None
        x_eval, shap_vals, exp_val = compute_tree_shap(art["model"], art["x_val"], max_samples=max_n, seed=cv_seed)
        label = f"{tree_name} (cap_125)"
        shap_summaries[label] = summarize_shap_attributions(list(x_eval.columns), shap_vals)
        if idx == 0:
            top_tree_eval = (x_eval, shap_vals, exp_val)

    # Local SHAP cases for the #1 tree model on test-matched window (RUL <= 145).
    assert top_tree_eval is not None
    x_eval_top, shap_top, exp_val_top = top_tree_eval
    top_art = fitted_artifacts[("causal_temporal", "cap_125", top_tree)]
    eval_indices = x_eval_top.index.to_numpy()
    y_true_eval = y_val_uncapped[eval_indices]
    y_pred_eval = top_art["y_pred"][eval_indices]
    errors_eval = y_pred_eval - y_true_eval
    mask_145 = y_true_eval <= 145

    idx_candidates = np.where(mask_145)[0]
    best_local_pos = int(idx_candidates[np.argmin(np.abs(errors_eval[idx_candidates]))])
    worst_late_pos = int(idx_candidates[np.argmax(errors_eval[idx_candidates])])
    worst_early_pos = int(idx_candidates[np.argmin(errors_eval[idx_candidates])])

    local_cases: dict[str, Any] = {}
    for case_name, pos in [
        ("most_accurate_in_test_range", best_local_pos),
        ("worst_late_prediction_in_test_range", worst_late_pos),
        ("worst_early_prediction_in_test_range", worst_early_pos),
    ]:
        orig_row_idx = int(eval_indices[pos])
        case_info = extract_local_case_explanation(
            x_eval_top.iloc[pos],
            shap_top[pos],
            exp_val_top,
            y_true=float(y_true_eval[pos]),
            y_pred=float(y_pred_eval[pos]),
        )
        case_info["unit_id"] = int(holdout_val.loc[orig_row_idx, "unit_id"])
        case_info["cycle"] = int(holdout_val.loc[orig_row_idx, "cycle"])
        local_cases[case_name] = case_info

    # 5. Save outputs and publication figures.
    out_dir = Path("experiments/stage1")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("reports/figures/stage1")
    fig_dir.mkdir(parents=True, exist_ok=True)

    holdout_df.to_csv(out_dir / "fd001_holdout_metrics.csv", index=False)
    holdout_agg.to_csv(out_dir / "fd001_holdout_summary.csv", index=False)
    cv_df.to_csv(out_dir / "fd001_cv5_metrics.csv", index=False)
    cv_agg.to_csv(out_dir / "fd001_cv5_summary.csv", index=False)
    oof_per_engine_df.to_csv(out_dir / "fd001_oof_per_engine_draws.csv", index=False)
    oof_per_engine_agg.to_csv(out_dir / "fd001_oof_per_engine_summary.csv", index=False)
    bucket_err_df.to_csv(out_dir / "fd001_error_by_lifecycle_bucket.csv", index=False)
    engine_err_df.to_csv(out_dir / "fd001_error_by_engine.csv", index=False)

    # Write Stage 1 summary rows to experiments/registry.csv.
    reg_df = cv_agg[cv_agg["slice"].isin(["all_rows", "rul_le_125", "rul_gt_125", test_slice_name, "per_engine_truncated"])].copy()
    reg_df.insert(0, "stage", "stage1_cv5")
    reg_df.insert(1, "subset", subset)
    reg_df.to_csv("experiments/registry.csv", index=False)

    figs = [
        _plot_model_comparison(cv_agg, fig_dir),
        _plot_capped_vs_uncapped_residuals(
            y_val_uncapped,
            fitted_artifacts[best_cap_key]["y_pred"],
            fitted_artifacts[best_uncap_key]["y_pred"],
            best_cap_name=f"{best_cap_row['model']} ({best_cap_row['feature_mode']})",
            best_uncap_name=f"{best_uncap_row['model']} ({best_uncap_row['feature_mode']})",
            fig_dir=fig_dir,
        ),
        _plot_validation_trajectories(
            holdout_val,
            y_val_uncapped,
            fitted_artifacts[best_cap_key]["y_pred"],
            fitted_artifacts[best_uncap_key]["y_pred"],
            best_cap_label=f"{best_cap_row['model']} (cap_125)",
            best_uncap_label=f"{best_uncap_row['model']} (uncapped)",
            fig_dir=fig_dir,
        ),
        _plot_shap_beeswarm(x_eval_top, shap_top, model_title=f"{top_tree}, causal_temporal, cap_125", fig_dir=fig_dir),
        _plot_shap_sensor_and_transform(shap_summaries, fig_dir),
        _plot_error_analysis_buckets(bucket_err_df, fig_dir),
    ]

    summary = {
        "subset": subset,
        "config": cfg,
        "dropped_sensors_holdout_train": fitted_artifacts[("causal_temporal", "cap_125", top_tree)]["preprocessor"].dropped_sensors_,
        "active_sensors_holdout_train": fitted_artifacts[("causal_temporal", "cap_125", top_tree)]["preprocessor"].active_sensors_,
        "best_capped_cv_test_range": best_cap_row.to_dict(),
        "best_uncapped_cv_test_range": best_uncap_row.to_dict(),
        "tree_ranking_cv_test_range": tree_ranking,
        "cv_summary_test_range": cv_test_slice.to_dict(orient="records"),
        "cv_summary_all_rows": cv_agg[cv_agg["slice"] == "all_rows"].to_dict(orient="records"),
        "cv_summary_rul_gt_125": cv_agg[cv_agg["slice"] == "rul_gt_125"].to_dict(orient="records"),
        "cv_summary_rul_le_125": cv_agg[cv_agg["slice"] == "rul_le_125"].to_dict(orient="records"),
        "oof_per_engine_summary": oof_per_engine_agg.to_dict(orient="records"),
        "holdout_summary_test_range": holdout_agg[holdout_agg["slice"] == test_slice_name].to_dict(orient="records"),
        "error_by_lifecycle_bucket": bucket_err_df.to_dict(orient="records"),
        "hardest_engines_cap125": engine_err_df[
            engine_err_df["config"] == f"{best_cap_row['model']} ({best_cap_row['feature_mode']}, cap_125)"
        ]
        .sort_values("rmse_le_145", ascending=False)
        .head(5)
        .to_dict(orient="records"),
        "shap_global": shap_summaries,
        "shap_local_cases": local_cases,
        "figures": [str(p.as_posix()) for p in figs],
    }
    (out_dir / "fd001_stage1_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    return summary
