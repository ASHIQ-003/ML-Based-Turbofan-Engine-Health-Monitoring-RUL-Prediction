"""CLI entry point for Stage 2A sequential LSTM benchmark on FD001."""

from __future__ import annotations

from turboguard.pipelines.stage2a_fd001_lstm import run_stage2a_fd001_lstm


def main() -> None:
    summary = run_stage2a_fd001_lstm("configs/stage2a_fd001_lstm.yaml")
    best_oof = summary["best_lstm_oof_truncated_100"]
    best_cv = summary["best_lstm_cv_test_range"]
    print("Stage 2A FD001 sequential LSTM benchmark complete.")
    print(
        f"  Best LSTM on Pooled OOF Truncated (N=100, 5 draws): "
        f"[{best_oof['feature_mode']}, {best_oof['rul_cap']}] "
        f"RMSE={best_oof['rmse_mean']:.2f}±{best_oof['rmse_std']:.2f}, "
        f"MAE={best_oof['mae_mean']:.2f}±{best_oof['mae_std']:.2f}, "
        f"S_100={best_oof['nasa_score_total_mean']:.1f}±{best_oof['nasa_score_total_std']:.1f}"
    )
    print(
        f"  Best LSTM on 5-Fold CV (RUL<=145): "
        f"[{best_cv['feature_mode']}, {best_cv['rul_cap']}] "
        f"RMSE={best_cv['rmse_mean']:.2f}±{best_cv['rmse_std']:.2f}, "
        f"MAE={best_cv['mae_mean']:.2f}, Mean_PHM08={best_cv['nasa_score_mean_mean']:.2f}"
    )
    print(f"  Generated {len(summary['figures'])} figures in reports/figures/stage2a/")


if __name__ == "__main__":
    main()
