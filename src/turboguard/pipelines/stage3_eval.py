"""Stage 3 Part B — Frozen model evaluation on untouched official NASA C-MAPSS test sets.

Reads ONLY pre-frozen models, preprocessors, and conformal calibrators from
`experiments/stage3/frozen/` after verifying all SHA-256 checksums in
`experiments/stage3/freeze_manifest.json`. Never retrains, refits, or modifies
any Stage 2B or Stage 3A artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from turboguard.data.ingest import compute_file_hashes, load_subset, verify_raw_manifest
from turboguard.data.rul import build_test_last_cycle_targets
from turboguard.evaluation.checkpoints import evaluate_checkpoint_predictions
from turboguard.evaluation.uncertainty import SplitConformalCalibrator, evaluate_intervals
from turboguard.pipelines.stage3_prepare import (
    _get_git_commit,
    _predict_lstm_ensemble,
    _predict_tabular_ensemble,
    load_frozen_lstm,
)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})


def verify_freeze_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Verify every config and frozen artifact SHA-256 recorded in freeze_manifest.json."""
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for section in ("config_sha256", "artifact_checksums"):
        for rel_path, expected_sha in manifest[section].items():
            target = Path(rel_path)
            if not target.is_file():
                raise FileNotFoundError(f"Missing frozen artifact required by manifest: {target}")
            actual_sha = compute_file_hashes(target)["sha256"]
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Frozen artifact checksum mismatch for {rel_path}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
    return manifest


def _make_stage3_test_figures(
    metrics_df: pd.DataFrame,
    uq_df: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    sub_cap = metrics_df[metrics_df["target_type"] == "capped_125"].copy()
    if not sub_cap.empty:
        subsets = ["FD001", "FD002", "FD003", "FD004"]
        lstm_vals = [float(sub_cap[(sub_cap["subset"] == s) & (sub_cap["model_role"] == "lstm")]["rmse"].iloc[0]) for s in subsets]
        tab_vals = [float(sub_cap[(sub_cap["subset"] == s) & (sub_cap["model_role"] == "tabular")]["rmse"].iloc[0]) for s in subsets]
        x = np.arange(len(subsets))
        w = 0.36
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(x - w / 2, lstm_vals, width=w, label="Frozen LSTM (seq_baselined, cap_125)")
        ax.bar(x + w / 2, tab_vals, width=w, label="Frozen Tabular (XGBoost FD001-3 / LightGBM FD004)")
        ax.set_xticks(x)
        ax.set_xticklabels(subsets)
        ax.set_ylabel("Official Test RMSE (cycles, capped-125)")
        ax.set_title("Stage 3 Part B: Official NASA C-MAPSS Test Set RMSE")
        ax.legend(fontsize=8)
        for xi, lv, tv in zip(x, lstm_vals, tab_vals):
            ax.text(xi - w / 2, lv + 0.3, f"{lv:.2f}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + w / 2, tv + 0.3, f"{tv:.2f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p1 = fig_dir / "03_stage3_official_test_rmse.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        paths.append(p1.as_posix())

    uq_lstm = uq_df[(uq_df["model_role"] == "lstm") & (uq_df["target_type"] == "capped_125")].copy()
    if not uq_lstm.empty:
        subsets = ["FD001", "FD002", "FD003", "FD004"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for conf, ax in zip([0.90, 0.95], axes):
            for method, marker in [("standard", "o"), ("normalized", "s")]:
                part = uq_lstm[(uq_lstm["confidence"] == conf) & (uq_lstm["conformal_method"] == method)]
                vals = [float(part[part["subset"] == s]["picp"].iloc[0]) for s in subsets]
                ax.plot(subsets, vals, marker=marker, linewidth=2, label=f"{method}")
            ax.axhline(conf, color="black", linestyle="--", linewidth=1, label=f"Nominal {conf:.2f}")
            ax.set_ylim(0.5, 1.05)
            ax.set_ylabel("Empirical Official-Test Coverage (PICP)")
            ax.set_title(f"{int(round(conf * 100))}% Interval Empirical Coverage")
            ax.legend(fontsize=8)
        fig.suptitle("Stage 3 Part B: Official Test Empirical Interval Coverage (LSTM)", y=1.02)
        fig.tight_layout()
        p2 = fig_dir / "04_stage3_official_test_uq.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        paths.append(p2.as_posix())

    return paths


def run_stage3_eval(cfg_path: str | Path = "configs/stage3_eval.yaml") -> dict[str, Any]:
    """Evaluate frozen Stage 3A models & conformal calibrators on official C-MAPSS test sets."""
    cfg_file = Path(cfg_path)
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]

    raw_dir = Path(exp_cfg["raw_dir"])
    raw_manifest_path = Path(exp_cfg["manifest_path"])
    verify_raw_manifest(raw_dir, raw_manifest_path)
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))

    out_dir = Path(exp_cfg["output_dir"])
    frozen_root = out_dir / "frozen"
    fig_dir = Path(exp_cfg["figure_dir"])
    freeze_manifest_path = out_dir / "freeze_manifest.json"
    freeze_manifest = verify_freeze_manifest(freeze_manifest_path)

    seeds = [int(s) for s in exp_cfg["seeds"]]
    rul_cap = int(cfg["checkpoints"]["rul_cap"])
    conf_levels = tuple(float(c) for c in cfg["uncertainty"]["confidence_levels"])
    early_d = float(cfg["evaluation"]["early_denom"])
    late_d = float(cfg["evaluation"]["late_denom"])

    metric_rows: list[dict[str, Any]] = []
    uq_rows: list[dict[str, Any]] = []
    pred_rows: list[pd.DataFrame] = []
    raw_test_hashes: dict[str, str] = {}

    for subset, sub_cfg in cfg["subsets"].items():
        print(f"\n=== Stage 3 Part B (Official Test): {subset} ===", flush=True)
        sub_lc = subset.lower()
        sub_frozen_dir = frozen_root / sub_lc
        tab_name = str(sub_cfg["tabular_comparator"])

        raw_test_hashes[f"test_{subset}.txt"] = raw_manifest["files"][f"test_{subset}.txt"]["sha256"]
        raw_test_hashes[f"RUL_{subset}.txt"] = raw_manifest["files"][f"RUL_{subset}.txt"]["sha256"]

        _, test_df, rul_series = load_subset(subset, raw_dir)
        test_sorted = test_df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        last_rows, y_test_uncap_ser = build_test_last_cycle_targets(test_sorted, rul_series, cap=None)
        y_test_uncap = y_test_uncap_ser.to_numpy(dtype=np.float64)
        y_test_cap = np.clip(y_test_uncap, a_min=0.0, a_max=float(rul_cap))

        is_last = (test_sorted["cycle"] == test_sorted.groupby("unit_id")["cycle"].transform("max")).to_numpy()
        unit_ids_last = test_sorted.loc[is_last, "unit_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(unit_ids_last, last_rows["unit_id"].to_numpy(dtype=np.int64)):
            raise RuntimeError(f"{subset}: unit_id ordering mismatch between test trajectory and RUL labels")

        # Reload frozen 3-seed LSTM ensemble
        lstm_models = [load_frozen_lstm(sub_frozen_dir, seed) for seed in seeds]

        # Reload frozen 3-seed tabular ensemble
        tab_models = []
        for seed in seeds:
            bundle = joblib.load(sub_frozen_dir / f"tabular_{tab_name}_seed_{seed}.joblib")
            tab_models.append((bundle["prep"], bundle["model"]))

        # Reload frozen conformal calibrators (never modified or refit)
        cal_payload = json.loads((sub_frozen_dir / "conformal_calibrators.json").read_text(encoding="utf-8"))
        calibrators = {
            role: {
                method: SplitConformalCalibrator.from_dict(cal_payload[role][method])
                for method in ("standard", "normalized")
            }
            for role in ("lstm", "tabular")
        }

        for role, model_label, pred_fn in [
            ("lstm", "lstm (seq_baselined, cap_125)", lambda d: _predict_lstm_ensemble(lstm_models, d)),
            ("tabular", f"{tab_name} (causal_temporal, cap_125)", lambda d: _predict_tabular_ensemble(tab_models, d)),
        ]:
            m_all, s_all = pred_fn(test_sorted)
            y_pred = np.clip(m_all[is_last], a_min=0.0, a_max=None)
            y_std = s_all[is_last]

            for tgt_name, y_t in [("capped_125", y_test_cap), ("uncapped", y_test_uncap)]:
                m = evaluate_checkpoint_predictions(y_t, y_pred, early_denom=early_d, late_denom=late_d)
                metric_rows.append(
                    {
                        "subset": subset,
                        "model_role": role,
                        "model_label": model_label,
                        "target_type": tgt_name,
                        **m,
                    }
                )

            per_engine_df = pd.DataFrame(
                {
                    "subset": subset,
                    "model_role": role,
                    "unit_id": unit_ids_last,
                    "last_cycle": last_rows["cycle"].to_numpy(dtype=np.int64),
                    "y_true_capped_125": y_test_cap,
                    "y_true_uncapped": y_test_uncap,
                    "y_pred": y_pred,
                    "ensemble_std": y_std,
                }
            )

            for method_name, cal in calibrators[role].items():
                scale_arg = y_std if cal.normalized else None
                for conf in conf_levels:
                    lo, hi = cal.predict_interval(y_pred, confidence=conf, scale=scale_arg, clip_lower_zero=True)
                    conf_tag = int(round(conf * 100))
                    per_engine_df[f"{method_name}_{conf_tag}_lo"] = lo
                    per_engine_df[f"{method_name}_{conf_tag}_hi"] = hi
                    for tgt_name, y_t in [("capped_125", y_test_cap), ("uncapped", y_test_uncap)]:
                        iv = evaluate_intervals(y_t, lo, hi)
                        uq_rows.append(
                            {
                                "subset": subset,
                                "model_role": role,
                                "model_label": model_label,
                                "target_type": tgt_name,
                                "conformal_method": method_name,
                                "confidence": float(conf),
                                "n_cal": int(cal.n_cal_),
                                "quantile": float(cal.quantiles_[float(conf)]),
                                **iv,
                            }
                        )
            pred_rows.append(per_engine_df)

    metrics_df = pd.DataFrame(metric_rows)
    uq_df = pd.DataFrame(uq_rows)
    preds_df = pd.concat(pred_rows, ignore_index=True)

    metrics_path = out_dir / "stage3_test_metrics.csv"
    uq_path = out_dir / "stage3_test_uq_metrics.csv"
    preds_path = out_dir / "stage3_test_predictions.csv"
    metrics_df.to_csv(metrics_path, index=False)
    uq_df.to_csv(uq_path, index=False)
    preds_df.to_csv(preds_path, index=False)

    figures = _make_stage3_test_figures(metrics_df, uq_df, fig_dir)

    test_manifest = {
        "stage": "stage3_part_b_official_test",
        "git_commit": _get_git_commit(),
        "freeze_manifest_sha256": compute_file_hashes(freeze_manifest_path)["sha256"],
        "freeze_git_commit": freeze_manifest["git_commit"],
        "seeds": seeds,
        "raw_test_and_rul_sha256": raw_test_hashes,
        "outputs": {
            metrics_path.as_posix(): compute_file_hashes(metrics_path)["sha256"],
            uq_path.as_posix(): compute_file_hashes(uq_path)["sha256"],
            preds_path.as_posix(): compute_file_hashes(preds_path)["sha256"],
        },
        "figures": figures,
    }
    manifest_out = out_dir / "test_eval_manifest.json"
    manifest_out.write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")
    print(f"\nStage 3 Part B complete. Test manifest written to {manifest_out}")
    return test_manifest
