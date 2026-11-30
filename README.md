# TurbofanGuard: ML-Based Turbofan Engine Health Monitoring & RUL Prediction

**TurbofanGuard** is a leakage-controlled, reproducible machine learning research pipeline for estimating the **Remaining Useful Life (RUL)** of simulated turbofan engines using the **NASA C-MAPSS** benchmark (`FD001`–`FD004`).

> **Scope & Safety Notice:** This is an ML research project using simulated run-to-failure trajectories from NASA C-MAPSS. Predictions estimate simulated cycles remaining before end-of-life; they are **not** aviation-certified maintenance or airworthiness determinations.

## Research Staging
- **Phases 0–2 (Complete):**
  - **Phase 0:** Verified literature review ([docs/literature_review.md](docs/literature_review.md))
  - **Phase 1:** Pre-modeling experimental protocol ([docs/research_protocol_v1.md](docs/research_protocol_v1.md))
  - **Phase 2:** Raw checksum manifest, data ingestion/validation, engine-disjoint split infrastructure, Figure-9-aligned PHM08 score verification, and exploratory data analysis across `FD001`–`FD004` ([docs/eda_report.md](docs/eda_report.md))
- **Stage 1 — FD001 Tabular & SHAP Benchmark (Complete):**
  - Baselines (`Mean`, `Linear Regression`, `Ridge`), `Random Forest`, `XGBoost`, and `LightGBM` across `snapshot` vs. past-only `causal_temporal` features and `cap_125` vs. `uncapped` RUL ([docs/stage1_results.md](docs/stage1_results.md)).
  - Top Stage 1 model on `FD001` pooled OOF truncated (`N=100`, 5 draws): **XGBoost (`causal_temporal`, `cap_125`)** — RMSE `14.73 ± 0.95`, MAE `11.15 ± 0.93`, $S_{100} = 355.8$.
- **Stage 2A — FD001 Sequential LSTM Benchmark (Complete & Frozen):**
  - 2-layer causal PyTorch LSTM (`seq_raw` vs. `seq_baselined` with causal `init_drift` from first 10 cycles) on identical engine-disjoint splits ([docs/stage2a_results.md](docs/stage2a_results.md)).
  - Top Stage 2A model on `FD001` pooled OOF truncated (`N=100`, 5 draws): **LSTM (`seq_baselined`, `cap_125`)** — RMSE `12.30 ± 0.78`, MAE `9.02 ± 0.72`, $S_{100} = 258.7$.
- **Stage 2B — Cross-Dataset Generalization (`FD002`, `FD003`, `FD004`) (Complete):**
  - Evaluates `LSTM` (`seq_baselined` & `seq_raw`) alongside `XGBoost` and `LightGBM` (Stage 1 configs) with train-only operating-regime normalization (`KMeans`, `n_regimes=6`) on multi-condition subsets (`FD002`, `FD004`) and dual fault modes (`FD003`, `FD004`) ([docs/stage2b_results.md](docs/stage2b_results.md)).
  - `LSTM (seq_baselined, cap_125)` OOF truncated RMSE across all subsets: `FD002` `13.74 ± 0.38` (vs. `XGBoost` `14.95`), `FD003` `12.66 ± 1.79` (vs. `XGBoost` `13.93`), `FD004` `14.36 ± 0.50` (vs. `LightGBM` `15.74`), while `seq_raw` (`18.56–19.33`) consistently trails tree baselines. H3 regime-normalization ablation confirmed (`-21.4%` RMSE on `FD002`, `-39.1%` on `FD004` for `seq_baselined`).
- **Stage 3 (Planned):** Early lifecycle checkpoints, calibrated uncertainty intervals (conformal/quantile), and final untouched official test-set evaluation.

## Repository Structure
```text
├── configs/                 # Reproducible experiment & split configuration (Stage 1, 2A, 2B)
├── data/
│   ├── manifests/           # SHA-256 / MD5 raw dataset integrity manifest
│   ├── processed/           # Derived engine-disjoint splits & EDA summaries
│   └── raw/                 # Immutable NASA C-MAPSS archive & extracted files (gitignored)
├── docs/                    # Literature review, protocol v1.0, EDA, Stage 1 & Stage 2A reports
├── experiments/             # Experiment registry and saved CSV/JSON metrics per stage
├── reports/figures/         # Publication-quality EDA, Stage 1, Stage 2A, and Stage 2B figures
├── scripts/                 # CLI scripts for data verification, EDA, Stage 1, 2A, and 2B
├── src/turboguard/          # Core Python package (data, features, models, evaluation, explain, pipelines)
└── tests/                   # Automated tests enforcing anti-leakage, regime norm & metric math
```

## Quickstart
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Verify raw dataset checksums & schema
.\.venv\Scripts\python.exe scripts\verify_data.py

# 3. Run automated integrity & anti-leakage tests (30 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Run Stage 1 / Stage 2A / Stage 2B benchmarks
.\.venv\Scripts\python.exe scripts\run_stage1_fd001.py
.\.venv\Scripts\python.exe scripts\run_stage2a_lstm.py
.\.venv\Scripts\python.exe -u scripts\run_stage2b_lstm.py --subset ALL --resume
```
