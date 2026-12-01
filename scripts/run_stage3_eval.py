"""CLI entry point for Stage 3 Part B (official NASA C-MAPSS test-set evaluation)."""

from __future__ import annotations

import argparse
from pathlib import Path

from turboguard.pipelines.stage3_eval import run_stage3_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 Part B official test-set evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage3_eval.yaml"),
        help="Path to Stage 3 evaluation YAML configuration.",
    )
    args = parser.parse_args()
    run_stage3_eval(args.config)


if __name__ == "__main__":
    main()
