"""CLI entry point for Stage 1 FD001 baseline, boosting, error analysis, and SHAP."""

from __future__ import annotations

from turboguard.pipelines.stage1_fd001 import run_stage1_fd001


def main() -> None:
    summary = run_stage1_fd001("configs/stage1_fd001.yaml")
    best_cap = summary["best_capped_cv_test_range"]
    best_uncap = summary["best_uncapped_cv_test_range"]
    print("Stage 1 FD001 benchmark complete.")
    print(f"  Active sensors ({len(summary['active_sensors_holdout_train'])}): {summary['active_sensors_holdout_train']}")
    print(f"  Dropped constant sensors: {summary['dropped_sensors_holdout_train']}")
    print(
        f"  Best capped (125) on 5-fold CV (RUL<=145): {best_cap['model']} [{best_cap['feature_mode']}] "
        f"RMSE={best_cap['rmse_mean']:.2f}±{best_cap['rmse_std']:.2f}, "
        f"MAE={best_cap['mae_mean']:.2f}, NASA_mean={best_cap['nasa_score_mean_mean']:.2f}"
    )
    print(
        f"  Best uncapped on 5-fold CV (RUL<=145):     {best_uncap['model']} [{best_uncap['feature_mode']}] "
        f"RMSE={best_uncap['rmse_mean']:.2f}±{best_uncap['rmse_std']:.2f}, "
        f"MAE={best_uncap['mae_mean']:.2f}, NASA_mean={best_uncap['nasa_score_mean_mean']:.2f}"
    )
    print(f"  Generated {len(summary['figures'])} figures in reports/figures/stage1/")


if __name__ == "__main__":
    main()
