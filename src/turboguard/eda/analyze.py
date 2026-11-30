"""Phase 2 Exploratory Data Analysis across NASA C-MAPSS FD001-FD004."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from turboguard.config import SENSOR_COLS, SENSOR_METADATA, SETTING_COLS, SUBSET_SPECS
from turboguard.data.ingest import load_subset
from turboguard.data.rul import add_training_rul

sns.set_theme(style="whitegrid", context="notebook")


def _series_summary(values: pd.Series | np.ndarray) -> dict[str, float]:
    """Compute concise summary statistics for a numeric 1D array."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def assign_operating_regimes(train_df: pd.DataFrame, n_regimes: int, seed: int = 42) -> np.ndarray:
    """Cluster training operating settings into discrete regimes (fit on train only)."""
    if n_regimes <= 1:
        return np.zeros(len(train_df), dtype=np.int64)
    scaler = StandardScaler()
    X_settings = scaler.fit_transform(train_df[SETTING_COLS].to_numpy(dtype=np.float64))
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=seed)
    return km.fit_predict(X_settings)


def compute_regime_normalized_sensors(
    train_df: pd.DataFrame,
    regimes: np.ndarray,
    eps: float = 1e-8,
) -> pd.DataFrame:
    """Z-score normalize sensor columns within each training operating regime."""
    work = train_df[SENSOR_COLS].copy()
    work["_regime"] = regimes
    grouped = work.groupby("_regime")[SENSOR_COLS]
    means = grouped.transform("mean")
    stds = grouped.transform("std").fillna(0.0)
    normed = (work[SENSOR_COLS] - means) / stds.where(stds > eps, 1.0)
    return normed


def analyze_subset(subset: str, raw_dir: str | Path, seed: int = 42) -> dict[str, Any]:
    """Run structural, regime, variance, and RUL correlation audit for one subset."""
    spec = SUBSET_SPECS[subset]
    train_df, test_df, test_rul = load_subset(subset, raw_dir=raw_dir)

    train_lengths = train_df.groupby("unit_id")["cycle"].max()
    test_lengths = test_df.groupby("unit_id")["cycle"].max()

    train_rul_raw = add_training_rul(train_df, cap=None)["rul"]
    train_rul_cap = add_training_rul(train_df, cap=125)["rul"]

    # Identify constant / near-constant sensors strictly from training data.
    raw_stds = train_df[SENSOR_COLS].std()
    regimes = assign_operating_regimes(train_df, spec.operating_conditions, seed=seed)
    regime_normed = compute_regime_normalized_sensors(train_df, regimes)

    # Within-regime std detects sensors that vary only across settings, not degradation.
    temp_df = train_df[SENSOR_COLS].copy()
    temp_df["_regime"] = regimes
    within_regime_std = temp_df.groupby("_regime")[SENSOR_COLS].std().mean(axis=0)

    constant_raw = [c for c in SENSOR_COLS if raw_stds[c] < 1e-4]
    constant_within_regime = [c for c in SENSOR_COLS if within_regime_std[c] < 1e-4]

    raw_corr_uncapped: dict[str, float] = {}
    regime_corr_uncapped: dict[str, float] = {}
    regime_corr_capped: dict[str, float] = {}

    for col in SENSOR_COLS:
        if raw_stds[col] < 1e-9:
            raw_corr_uncapped[col] = 0.0
        else:
            r, _ = spearmanr(train_df[col], train_rul_raw)
            raw_corr_uncapped[col] = 0.0 if np.isnan(r) else float(r)

        if within_regime_std[col] < 1e-9:
            regime_corr_uncapped[col] = 0.0
            regime_corr_capped[col] = 0.0
        else:
            r_u, _ = spearmanr(regime_normed[col], train_rul_raw)
            r_c, _ = spearmanr(regime_normed[col], train_rul_cap)
            regime_corr_uncapped[col] = 0.0 if np.isnan(r_u) else float(r_u)
            regime_corr_capped[col] = 0.0 if np.isnan(r_c) else float(r_c)

    # Compute regime centroids on training operating settings.
    regime_summary = []
    settings_with_reg = train_df[SETTING_COLS].copy()
    settings_with_reg["regime"] = regimes
    for reg_id, grp in settings_with_reg.groupby("regime"):
        regime_summary.append(
            {
                "regime_id": int(reg_id),
                "n_rows": int(len(grp)),
                "share": float(len(grp) / len(settings_with_reg)),
                "setting_1_mean": float(grp["setting_1"].mean()),
                "setting_2_mean": float(grp["setting_2"].mean()),
                "setting_3_mean": float(grp["setting_3"].mean()),
            }
        )

    return {
        "subset": subset,
        "operating_conditions": spec.operating_conditions,
        "fault_modes": list(spec.fault_modes),
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "n_train_engines": int(train_df["unit_id"].nunique()),
        "n_test_engines": int(test_df["unit_id"].nunique()),
        "train_missing_count": int(train_df.isna().sum().sum()),
        "test_missing_count": int(test_df.isna().sum().sum()),
        "train_duplicate_count": int(train_df.duplicated(subset=["unit_id", "cycle"]).sum()),
        "test_duplicate_count": int(test_df.duplicated(subset=["unit_id", "cycle"]).sum()),
        "train_cycle_length_stats": _series_summary(train_lengths),
        "test_observed_length_stats": _series_summary(test_lengths),
        "test_true_rul_stats": _series_summary(test_rul),
        "pct_train_rows_above_cap_125": float(np.mean(train_rul_raw > 125) * 100.0),
        "constant_sensors_raw": constant_raw,
        "constant_sensors_within_regime": constant_within_regime,
        "sensor_raw_std": {c: float(raw_stds[c]) for c in SENSOR_COLS},
        "sensor_within_regime_std": {c: float(within_regime_std[c]) for c in SENSOR_COLS},
        "raw_spearman_uncapped_rul": raw_corr_uncapped,
        "regime_spearman_uncapped_rul": regime_corr_uncapped,
        "regime_spearman_capped_rul": regime_corr_capped,
        "regimes": regime_summary,
    }


def _plot_lifecycle_and_rul(
    datasets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]],
    fig_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    train_rows = []
    test_rows = []
    for subset, (tr_df, _, te_rul) in datasets.items():
        lengths = tr_df.groupby("unit_id")["cycle"].max()
        for val in lengths:
            train_rows.append({"Subset": subset, "Total Cycles to Failure": int(val)})
        for val in te_rul:
            test_rows.append({"Subset": subset, "True Terminal RUL": int(val)})

    sns.boxplot(
        data=pd.DataFrame(train_rows),
        x="Subset",
        y="Total Cycles to Failure",
        hue="Subset",
        legend=False,
        ax=axes[0],
        palette="Blues",
    )
    axes[0].set_title("Training Fleet Run-to-Failure Lifetimes")
    axes[0].set_ylabel("Total Operating Cycles")

    sns.boxplot(
        data=pd.DataFrame(test_rows),
        x="Subset",
        y="True Terminal RUL",
        hue="Subset",
        legend=False,
        ax=axes[1],
        palette="Oranges",
    )
    axes[1].axhline(125, color="crimson", linestyle="--", linewidth=1.2, label="Common Cap = 125")
    axes[1].set_title("Official Test Set True Terminal RUL")
    axes[1].set_ylabel("True Remaining Useful Life (cycles)")
    axes[1].legend(loc="upper right")

    fig.suptitle("NASA C-MAPSS Lifecycle and Target Distributions Across Subsets", y=1.02)
    fig.tight_layout()
    out = fig_dir / "01_lifecycle_and_rul_distributions.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_operating_regimes(
    datasets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]],
    fig_dir: Path,
    seed: int = 42,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (subset, (tr_df, _, _)) in zip(axes.flat, datasets.items()):
        spec = SUBSET_SPECS[subset]
        regimes = assign_operating_regimes(tr_df, spec.operating_conditions, seed=seed)
        sample = tr_df.sample(n=min(5000, len(tr_df)), random_state=seed)
        sample_reg = regimes[sample.index]
        sns.scatterplot(
            x=sample["setting_1"],
            y=sample["setting_2"],
            hue=sample_reg,
            palette="tab10",
            s=18,
            alpha=0.65,
            legend=spec.operating_conditions > 1,
            ax=ax,
        )
        ax.set_title(f"{subset}: {spec.operating_conditions} Operating Regime(s)")
        ax.set_xlabel("setting_1 (Altitude proxy)")
        ax.set_ylabel("setting_2 (Mach proxy)")
        if spec.operating_conditions > 1:
            ax.legend(title="Regime", fontsize=8, title_fontsize=8, loc="best")

    fig.suptitle("Operating Setting Clusters Across C-MAPSS Subsets (Training Data)", y=1.01)
    fig.tight_layout()
    out = fig_dir / "02_operating_regimes_overview.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fd001_degradation_trends(
    fd001_train: pd.DataFrame,
    summary_fd001: dict[str, Any],
    fig_dir: Path,
) -> Path:
    # Select top 6 sensors by absolute Spearman correlation with uncapped RUL on FD001.
    corrs = summary_fd001["regime_spearman_uncapped_rul"]
    top_sensors = sorted(corrs, key=lambda c: abs(corrs[c]), reverse=True)[:6]

    df = fd001_train.copy()
    max_cyc = df.groupby("unit_id")["cycle"].transform("max")
    df["life_pct"] = (df["cycle"] / max_cyc * 100.0).round().clip(0, 100)
    # Standardize within FD001 train only for cross-sensor trajectory comparison.
    df[top_sensors] = (df[top_sensors] - df[top_sensors].mean()) / df[top_sensors].std()

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for ax, col in zip(axes.flat, top_sensors):
        stats = df.groupby("life_pct")[col].quantile([0.25, 0.50, 0.75]).unstack()
        stats.columns = ["p25", "median", "p75"]
        ax.plot(stats.index, stats["median"], color="navy", linewidth=2, label="Fleet median")
        ax.fill_between(stats.index, stats["p25"], stats["p75"], color="steelblue", alpha=0.25, label="IQR (25%-75%)")
        info = SENSOR_METADATA[col]
        ax.set_title(f"{col} ({info.symbol}) | rho={corrs[col]:+.2f}")
        ax.set_ylabel("Standardized reading")
        ax.set_xlabel("Lifecycle progress (%)")
        ax.axvline(40, color="gray", linestyle=":", linewidth=1)

    axes.flat[0].legend(loc="best", fontsize=8)
    fig.suptitle("FD001 Top Informative Sensor Trajectories Across Engine Lifecycle", y=1.01)
    fig.tight_layout()
    out = fig_dir / "03_fd001_sensor_degradation_trends.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_correlation_heatmaps(summary: dict[str, Any], fig_dir: Path) -> Path:
    subsets = list(summary["subsets"].keys())
    raw_mat = pd.DataFrame(
        {s: summary["subsets"][s]["raw_spearman_uncapped_rul"] for s in subsets},
        index=SENSOR_COLS,
    )
    reg_mat = pd.DataFrame(
        {s: summary["subsets"][s]["regime_spearman_uncapped_rul"] for s in subsets},
        index=SENSOR_COLS,
    )
    row_labels = [f"{c} ({SENSOR_METADATA[c].symbol})" for c in SENSOR_COLS]
    raw_mat.index = row_labels
    reg_mat.index = row_labels

    fig, axes = plt.subplots(1, 2, figsize=(13, 9), sharey=True)
    sns.heatmap(raw_mat, cmap="RdBu_r", center=0.0, vmin=-0.85, vmax=0.85, annot=True, fmt=".2f", linewidths=0.4, ax=axes[0], cbar=False)
    axes[0].set_title("Raw Sensor vs. RUL (Spearman rho)\nNotice signal masked in FD002/FD004!")

    sns.heatmap(reg_mat, cmap="RdBu_r", center=0.0, vmin=-0.85, vmax=0.85, annot=True, fmt=".2f", linewidths=0.4, ax=axes[1])
    axes[1].set_title("Regime-Conditioned Sensor vs. RUL (Spearman rho)\nDegradation signal recovered in FD002/FD004!")

    fig.suptitle("Sensor-to-RUL Correlation Before vs. After Operating-Regime Conditioning", y=1.01)
    fig.tight_layout()
    out = fig_dir / "04_sensor_rul_correlations_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fd001_vs_fd003_faults(
    fd001_train: pd.DataFrame,
    fd003_train: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    # Compare late-life (RUL <= 20) minus healthy-life (RUL >= 130) standardized shift.
    def _late_vs_healthy_shift(df: pd.DataFrame) -> pd.Series:
        rul = add_training_rul(df, cap=None)["rul"]
        stds = df[SENSOR_COLS].std()
        stds = stds.where(stds >= 1e-4, np.nan)
        healthy = df.loc[rul >= 130, SENSOR_COLS].mean()
        late = df.loc[rul <= 20, SENSOR_COLS].mean()
        return ((late - healthy) / stds).fillna(0.0)

    shift_df = pd.DataFrame(
        {
            "FD001 (HPC only)": _late_vs_healthy_shift(fd001_train),
            "FD003 (HPC + Fan)": _late_vs_healthy_shift(fd003_train),
        }
    )
    # Keep sensors that show nontrivial shift in at least one subset.
    active = shift_df.loc[(shift_df.abs().max(axis=1) > 0.05)].copy()
    active.index = [f"{c} ({SENSOR_METADATA[c].symbol})" for c in active.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    active.plot(kind="barh", ax=ax, color=["#1f77b4", "#ff7f0e"])
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized Late-Life Drift (Mean[RUL<=20] - Mean[RUL>=130]) / SD")
    ax.set_title("Fault-Mode Divergence: FD001 (Single HPC Fault) vs. FD003 (HPC + Fan Faults)")
    fig.tight_layout()
    out = fig_dir / "05_fd001_vs_fd003_fault_mode_signatures.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_rul_capping_effect(fd001_train: pd.DataFrame, fig_dir: Path) -> Path:
    df_raw = add_training_rul(fd001_train, cap=None)
    df_cap = add_training_rul(fd001_train, cap=125)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(df_raw["rul"], bins=40, alpha=0.6, label="Uncapped RUL", color="steelblue")
    axes[0].hist(df_cap["rul"], bins=40, alpha=0.6, label="Capped RUL (R_max=125)", color="darkorange")
    axes[0].axvline(125, color="crimson", linestyle="--", linewidth=1.2)
    axes[0].set_title("FD001 Training Target Distribution: Uncapped vs. Capped")
    axes[0].set_xlabel("Remaining Useful Life (cycles)")
    axes[0].set_ylabel("Observation Row Count")
    axes[0].legend()

    # Plot mean absolute departure from early-life baseline (cycles <= 20) vs. RUL bucket.
    active_cols = [c for c in SENSOR_COLS if fd001_train[c].std() > 1e-4]
    early_mask = df_raw["cycle"] <= 20
    early_mean = df_raw.loc[early_mask, active_cols].mean()
    early_std = df_raw.loc[early_mask, active_cols].std().replace(0.0, 1.0)
    z = (df_raw[active_cols] - early_mean) / early_std
    df_raw["mean_abs_z"] = z.abs().mean(axis=1)
    df_raw["rul_bin"] = (df_raw["rul"] // 15) * 15
    binned = df_raw.groupby("rul_bin")["mean_abs_z"].mean()
    binned = binned[binned.index <= 250]

    axes[1].plot(binned.index, binned.values, marker="o", color="teal")
    axes[1].axvline(125, color="crimson", linestyle="--", linewidth=1.2, label="Cap = 125 inflection")
    axes[1].invert_xaxis()
    axes[1].set_title("FD001 Departure from Early-Life Baseline vs. RUL")
    axes[1].set_xlabel("True RUL (cycles, decreasing toward failure ->)")
    axes[1].set_ylabel("Mean |z-score| vs. healthy baseline (cycles 1-20)")
    axes[1].legend()

    fig.suptitle("Empirical Justification for Testing Capped (125) vs. Uncapped RUL", y=1.02)
    fig.tight_layout()
    out = fig_dir / "06_rul_capping_and_early_observability.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def run_full_eda(
    raw_dir: str | Path = "data/raw",
    summary_out: str | Path = "experiments/eda/phase2_eda_summary.json",
    fig_dir: str | Path = "reports/figures/eda",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute complete Phase 2 EDA across FD001-FD004 and persist outputs."""
    subsets_summary: dict[str, Any] = {}
    datasets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}

    for subset in SUBSET_SPECS:
        datasets[subset] = load_subset(subset, raw_dir=raw_dir)
        subsets_summary[subset] = analyze_subset(subset, raw_dir=raw_dir, seed=seed)

    summary = {"seed": seed, "subsets": subsets_summary}

    fig_root = Path(fig_dir)
    fig_root.mkdir(parents=True, exist_ok=True)
    generated_figs = [
        _plot_lifecycle_and_rul(datasets, fig_root),
        _plot_operating_regimes(datasets, fig_root, seed=seed),
        _plot_fd001_degradation_trends(datasets["FD001"][0], subsets_summary["FD001"], fig_root),
        _plot_correlation_heatmaps(summary, fig_root),
        _plot_fd001_vs_fd003_faults(datasets["FD001"][0], datasets["FD003"][0], fig_root),
        _plot_rul_capping_effect(datasets["FD001"][0], fig_root),
    ]
    summary["figures"] = [str(p.as_posix()) for p in generated_figs]

    out_path = Path(summary_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
