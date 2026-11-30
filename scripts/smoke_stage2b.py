"""Quick smoke test: one holdout fold per dataset to verify Stage 2B pipeline is functional."""

from __future__ import annotations

import json
import sys
import time

import yaml

from turboguard.data.ingest import load_subset, verify_raw_manifest
from turboguard.data.rul import add_training_rul
from turboguard.pipelines.stage1_fd001 import _subset_by_units
from turboguard.pipelines.stage2b_lstm import _fit_and_eval_lstm

CONFIGS = {
    "FD002": "configs/stage2b_fd002_lstm.yaml",
    "FD003": "configs/stage2b_fd003_lstm.yaml",
    "FD004": "configs/stage2b_fd004_lstm.yaml",
}

results: list[str] = []
for subset, cfg_path in CONFIGS.items():
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    verify_raw_manifest(cfg["experiment"]["raw_dir"], "data/manifests/raw_checksums.json")
    df, _, _ = load_subset(subset, raw_dir=cfg["experiment"]["raw_dir"])
    sp = json.loads(open(cfg["experiment"]["split_manifest"], encoding="utf-8").read())

    tr = _subset_by_units(df, sp["holdout"]["train_units"])
    va = _subset_by_units(df, sp["holdout"]["val_units"])

    # Only smoke seq_baselined cap_125 (the primary variant) per dataset
    threshold = int(cfg["targets"]["test_range_rul_threshold"])
    threshold_key = f"rul_le_{threshold}"
    for seq_mode in ("seq_raw", "seq_baselined"):
        t0 = time.perf_counter()
        rec, yp, reg = _fit_and_eval_lstm(tr, va, seq_mode, 125, 42, cfg)
        dt = time.perf_counter() - t0
        s145 = rec["metrics_by_slice"][threshold_key]
        strunc = rec["metrics_by_slice"]["per_engine_truncated"]
        diag = reg.diagnostics_
        msg = (
            f"[OK] {subset} {seq_mode} cap_125 {dt:.1f}s | "
            f"rul_le_{threshold}: RMSE={s145['rmse']:.2f} MAE={s145['mae']:.2f} | "
            f"per_eng_trunc: RMSE={strunc['rmse']:.2f} MAE={strunc['mae']:.2f} | "
            f"epochs={diag['epochs_run']} best={diag['best_epoch']} "
            f"regime_norm={cfg['features']['use_regime_normalization']}"
        )
        print(msg)
        sys.stdout.flush()
        results.append(msg)

print("\nSmoke test PASSED — Stage 2B pipeline functional on FD002, FD003, FD004.")
