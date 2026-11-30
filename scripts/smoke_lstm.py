"""Quick smoke test: single holdout fold LSTM fit + eval to check speed and correctness."""
import json
import sys
import time
import yaml

from turboguard.data.ingest import load_subset, verify_raw_manifest
from turboguard.pipelines.stage1_fd001 import _subset_by_units
from turboguard.pipelines.stage2a_fd001_lstm import _fit_and_eval_lstm

cfg = yaml.safe_load(open("configs/stage2a_fd001_lstm.yaml", encoding="utf-8"))
verify_raw_manifest(cfg["experiment"]["raw_dir"], "data/manifests/raw_checksums.json")
df, _, _ = load_subset("FD001", raw_dir=cfg["experiment"]["raw_dir"])
sp = json.loads(open(cfg["experiment"]["split_manifest"], encoding="utf-8").read())

tr = _subset_by_units(df, sp["holdout"]["train_units"])
va = _subset_by_units(df, sp["holdout"]["val_units"])

for seq_mode in ("seq_raw", "seq_baselined"):
    for cap in (125, None):
        cap_label = "uncapped" if cap is None else f"cap_{cap}"
        t0 = time.perf_counter()
        rec, yp, reg = _fit_and_eval_lstm(tr, va, seq_mode, cap, 42, cfg)
        dt = time.perf_counter() - t0
        s145 = rec["metrics_by_slice"]["rul_le_145"]
        s100 = rec["metrics_by_slice"]["per_engine_truncated"]
        diag = reg.diagnostics_
        print(
            f"[OK] {seq_mode} {cap_label} {dt:.1f}s | "
            f"rul_le_145: RMSE={s145['rmse']:.2f} MAE={s145['mae']:.2f} | "
            f"per_eng_trunc(20): RMSE={s100['rmse']:.2f} MAE={s100['mae']:.2f} | "
            f"epochs={diag['epochs_run']} best={diag['best_epoch']} es_rmse={diag['inner_es_rmse']:.2f}"
        )
        sys.stdout.flush()

print("Smoke test PASSED")
