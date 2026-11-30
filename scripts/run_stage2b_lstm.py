"""CLI entry point for Stage 2B benchmark (FD002, FD003, FD004).

Usage: python -u scripts/run_stage2b_lstm.py --subset ALL
"""

from __future__ import annotations

import argparse

from pathlib import Path

from turboguard.pipelines.stage2b_lstm import build_cross_dataset_summary, run_subset_benchmark

CONFIGS = {
    "FD003": "configs/stage2b_fd003_lstm.yaml",
    "FD002": "configs/stage2b_fd002_lstm.yaml",
    "FD004": "configs/stage2b_fd004_lstm.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2B cross-dataset benchmark.")
    parser.add_argument("--subset", choices=["FD002", "FD003", "FD004", "ALL"], default="ALL")
    parser.add_argument("--resume", action="store_true", help="Skip subsets with existing stage2b summary JSON.")
    args = parser.parse_args()

    targets = list(CONFIGS.keys()) if args.subset == "ALL" else [args.subset]
    for subset in targets:
        summary_path = Path(f"experiments/stage2b/{subset.lower()}/{subset.lower()}_stage2b_summary.json")
        if args.resume and summary_path.exists():
            print(f"\n[Skip] {subset} summary already exists: {summary_path}", flush=True)
            continue
        print(f"\n{'=' * 60}\nStage 2B — {subset}\n{'=' * 60}", flush=True)
        run_subset_benchmark(CONFIGS[subset])

    cross_df = build_cross_dataset_summary()
    print("\nStage 2B complete for:", targets, f"(cross_dataset rows={len(cross_df)})", flush=True)


if __name__ == "__main__":
    main()
