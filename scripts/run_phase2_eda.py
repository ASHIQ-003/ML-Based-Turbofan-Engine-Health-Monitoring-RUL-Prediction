"""CLI entry point to execute Phase 2 EDA across FD001-FD004."""

from __future__ import annotations

from turboguard.config import load_config
from turboguard.eda.analyze import run_full_eda


def main() -> None:
    cfg = load_config("configs/base.yaml")
    summary = run_full_eda(
        raw_dir=cfg["data"]["raw_dir"],
        summary_out="experiments/eda/phase2_eda_summary.json",
        fig_dir="reports/figures/eda",
        seed=int(cfg["project"]["seed"]),
    )
    print("Phase 2 EDA complete. Summary per subset:")
    for subset, info in summary["subsets"].items():
        len_stats = info["train_cycle_length_stats"]
        rul_stats = info["test_true_rul_stats"]
        print(
            f"  {subset}: train_rows={info['train_shape'][0]}, "
            f"cycles=[{int(len_stats['min'])}..{int(len_stats['max'])}] (med={len_stats['median']:.1f}), "
            f"test_RUL=[{int(rul_stats['min'])}..{int(rul_stats['max'])}], "
            f"const_raw={info['constant_sensors_raw']}, "
            f"const_within_regime={info['constant_sensors_within_regime']}"
        )
    print(f"Generated {len(summary['figures'])} figures in reports/figures/eda/")


if __name__ == "__main__":
    main()
