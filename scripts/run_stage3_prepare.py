"""CLI entry point for Stage 3 Part A (Validation Checkpoints, Conformal UQ, and Model Freeze).

Does NOT touch official test sets or RUL_FD00*.txt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turboguard.pipelines.stage3_prepare import run_stage3_prepare


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 Part A (checkpoints, conformal UQ, model freeze).")
    parser.add_argument("--config", default="configs/stage3_eval.yaml", help="Path to Stage 3 config YAML.")
    args = parser.parse_args()
    run_stage3_prepare(args.config)


if __name__ == "__main__":
    main()
