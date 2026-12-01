# ML-Based-Turbofan-Engine-Health-Monitoring-RUL-Prediction

**ML-Based-Turbofan-Engine-Health-Monitoring-RUL-Prediction** is a leakage-controlled, reproducible machine learning research pipeline for estimating the **Remaining Useful Life (RUL)** and calibrated prediction intervals of simulated turbofan engines using the **NASA C-MAPSS** benchmark (`FD001`–`FD004`).

> **Scope & Safety Notice:** This is a benchmark research study built on simulated run-to-failure trajectories from NASA C-MAPSS. It is **not** deployed in real aircraft, has **not** been validated on live engine sensors, and must not be used for airworthiness or operational maintenance decisions.

---

## Table of Contents

1. [Project Identity](#1-project-identity)
2. [Research Overview](#2-research-overview)
3. [Key Features](#3-key-features)
4. [Architecture and Methodology](#4-architecture-and-methodology)
5. [Model Configurations](#5-model-configurations)
6. [Complete Experimental Results](#6-complete-experimental-results)
7. [Scientific Findings and Limitations](#7-scientific-findings-and-limitations)
8. [Visual Results](#8-visual-results)
9. [Repository Structure](#9-repository-structure)
10. [Installation and Usage](#10-installation-and-usage)
11. [Reproducibility](#11-reproducibility)
12. [License and Acknowledgements](#12-license-and-acknowledgements)
13. [Future Work](#13-future-work)

---

## 1. Project Identity

In condition-based predictive maintenance, **Remaining Useful Life (RUL)** is the number of operating cycles an engine can continue running before reaching functional failure. Accurate RUL estimation—paired with calibrated uncertainty intervals—enables maintenance teams to schedule inspections proactively rather than relying on fixed-interval overhauls or reacting to unexpected failures.

**ML-Based-Turbofan-Engine-Health-Monitoring-RUL-Prediction** implements an end-to-end, strictly causal research workflow:

```text
Simulated sensor & operating-setting trajectories
  → Train-only preprocessing & causal feature engineering
  → 3-seed ML / sequence prediction (LSTM, XGBoost, LightGBM)
  → Independent split-conformal uncertainty calibration
  → Estimated remaining cycles + prediction intervals
```

---

## 2. Research Overview

The **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset (Saxena et al., 2008) provides multivariate run-to-failure time series across four subsets (`FD001`–`FD004`) with 3 operational settings and 21 sensor channels (`s1`–`s21`):

| Subset | Train Engines | Official Test Engines | Operating Conditions | Fault Modes |
| :--- | :---: | :---: | :---: | :--- |
| **FD001** | 100 | 100 | 1 (Sea Level) | 1 (HPC degradation) |
| **FD002** | 260 | 259 | 6 | 1 (HPC degradation) |
| **FD003** | 100 | 100 | 1 (Sea Level) | 2 (HPC + Fan degradation) |
| **FD004** | 249 | 248 | 6 | 2 (HPC + Fan degradation) |

Single-regime subsets (`FD001`, `FD003`) isolate degradation trends, whereas multi-regime subsets (`FD002`, `FD004`) introduce large operating-condition shifts that mask degradation unless normalized per regime. Dual-fault subsets (`FD003`, `FD004`) test whether models can track multiple competing failure modes.

---

## 3. Key Features

All capabilities below are implemented and verified in `src/turboguard/` and `tests/`:

- **Dataset ingestion & integrity verification:** SHA-256/MD5 raw manifest checks, schema validation, and consecutive-cycle verification (`src/turboguard/data/ingest.py`).
- **Causal temporal feature engineering:** Past-only rolling means/stds (`w ∈ {5, 15, 30}`), causal OLS slopes (`w ∈ {15, 30}`), and engine-relative `init_drift` computed from each engine's first $\le 10$ cycles (`src/turboguard/features/causal.py`).
- **Train-only operating-regime normalization:** `KMeans` clustering ($K=6$ on `[setting_1, setting_2, setting_3]`) and per-regime sensor z-scoring fitted strictly on training engines for `FD002` and `FD004` (`src/turboguard/features/preprocessing.py`).
- **Tabular & sequence models:** `Mean`, `LinearRegression`, `Ridge`, `RandomForest`, `XGBoost`, `LightGBM` (`src/turboguard/models/registry.py`) and a 2-layer causal PyTorch `LSTMSequenceRegressor` (`src/turboguard/models/lstm.py`).
- **Capped-125 RUL target formulation:** Piecewise-linear target capping $\text{RUL}_{\text{target}} = \min(\text{actual\_RUL}, 125)$ alongside uncapped evaluations (`src/turboguard/data/rul.py`).
- **Retrospective & fixed-cycle checkpoints:** Physical trajectory truncation prior to feature construction at `50%`, `70%`, `90%` life fractions and `30, 60, 90, 120` operating cycles (`src/turboguard/evaluation/checkpoints.py`).
- **Engine-disjoint partitioning:** Strict `unit_id`-level separation across training/fit, conformal calibration, validation-assessment, and untouched official test sets (`src/turboguard/data/splits.py`, `src/turboguard/pipelines/stage3_prepare.py`).
- **Split-conformal uncertainty quantification:** Standard and ensemble-std-normalized split conformal intervals using the finite-sample $\lceil (n+1)(1-\alpha) \rceil / n$ quantile (`src/turboguard/evaluation/uncertainty.py`).
- **Frozen artifact serialization & manifest checksums:** Separate `.pt` weights, `.joblib` preprocessors/trees, `conformal_calibrators.json`, and SHA-256 verification in `freeze_manifest.json` and `test_eval_manifest.json`.

---

## 4. Architecture and Methodology

```mermaid
flowchart TD
    A["Raw NASA C-MAPSS Data (train_FD00*.txt)"] --> B["3-Way Engine-Disjoint Split (60% Fit / 20% Cal / 20% Val)"]
    B --> C["Fit Engines Only: Preprocessing, KMeans (K=6), Causal Features / Sequences"]
    C --> D["Train 3-Seed Ensembles (Seeds: 42, 101, 202) — LSTM & Tabular"]
    D --> E["Calibration Engines: Compute 1 Score/Engine (per_engine_truncated)"]
    E --> F["Split-Conformal Calibrators (90% & 95%, Standard & Normalized)"]
    D --> G["Frozen Artifacts + freeze_manifest.json (SHA-256 Verified)"]
    F --> G
    G --> H["Stage 3A: Independent Validation Checkpoints (50/70/90%, Cycles 30..120)"]
    G --> I["Stage 3B: Untouched Official Test Sets (test_FD00*.txt & RUL_FD00*.txt)"]
```

### Partitioning & Leakage Controls
- **Training / Fit partition (`fit_units`, 60% of `train_FD00*.txt`):** Used exclusively to fit `FoldPreprocessor`, `SequencePreprocessor`, `KMeans` regime centroids, scalers, and model weights. LSTM early stopping uses an inner engine-disjoint subset of `fit_units` only.
- **Calibration partition (`cal_units`, 20% of `train_FD00*.txt`):** Never enters model fitting or preprocessing fitting. Generates **one** residual score per calibration engine from `per_engine_truncated` (`7 <= true_RUL <= 145`) to fit `SplitConformalCalibrator`.
- **Validation-assessment partition (`val_units`, 20% of `train_FD00*.txt`):** Completely disjoint from both `fit_units` and `cal_units`; used in Stage 3A for checkpoint and UQ diagnostics.
- **Official test sets (`test_FD00*.txt`, `RUL_FD00*.txt`):** Completely untouched during Stages 1, 2A, 2B, and 3A; evaluated once in Stage 3B using the frozen Stage 3A artifacts.

### Three-Seed Ensemble & `cap_125` Target
- **Ensemble:** Every frozen model in Stage 3 uses 3 seeds (`42, 101, 202`). Predictions are averaged across the 3 seeds (`ensemble_mean`) before conformal calibration and evaluation; `ensemble_std` serves as the difficulty scale for normalized conformal intervals (`scale_floor = 1.0`).
- **Target capping vs. output clipping:** Primary training and evaluation use $\text{RUL}_{\text{target}} = \min(\text{actual\_RUL}, 125)$. During inference (`stage3_prepare.py`, `stage3_eval.py`), predictions are clipped only at zero below (`np.clip(..., a_min=0.0, a_max=None)`) and are **not** hard-clipped at `125` (38 official test predictions slightly exceed `125`, up to `128.53`). Likewise, conformal interval lower bounds are clipped at `0.0` (`clip_lower_zero=True`), while upper bounds are not clipped at `125`.

---

## 5. Model Configurations

Frozen Stage 3 configurations verified against `configs/stage3_eval.yaml`, `configs/stage1_fd001.yaml`, and `configs/stage2{a,b}_*_lstm.yaml`:

| Component | Setting |
| :--- | :--- |
| **LSTM Architecture** | `seq_baselined` (causal `CausalLSTMNet`) |
| **LSTM Hyperparameters** | `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `seq_len=30`, `init_baseline_cycles=10`, `batch_size=256`, `lr=1e-3`, `weight_decay=1e-4`, `max_epochs=60`, `patience=10` |
| **Ensemble Seeds** | `42, 101, 202` |
| **Regime Normalization** | `FD001`: Disabled · `FD002`: Enabled (`K=6`) · `FD003`: Disabled · `FD004`: Enabled (`K=6`) |
| **Tabular Comparators** | `FD001`–`FD003`: `XGBoost` (`causal_temporal`) · `FD004`: `LightGBM` (`causal_temporal`) |
| **XGBoost Params** | `n_estimators=400`, `learning_rate=0.05`, `max_depth=5`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=2.0`, `tree_method=hist` |
| **LightGBM Params** | `n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=2.0` |

---

## 6. Complete Experimental Results

> **Evaluation Separation:** Stage 1/2B (5-fold CV / pooled OOF), Stage 3A (60/20/20 engine-disjoint validation), and Stage 3B (untouched official NASA test sets) use different evaluation partitions and sample counts and are reported separately below.

### A. Stage 1 — `FD001` Tabular Baseline (`per_engine_truncated_100`, Pooled OOF $N=100$, 5 Draws)

| Model | Features (`p`) | Target | RMSE ± $\sigma$ | MAE ± $\sigma$ | $R^2$ | PHM08 Total $S_{100}$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | `causal_temporal` (154) | `cap_125` | **14.73 ± 0.95** | **11.15 ± 0.93** | **0.853** | **355.8 ± 75.6** |
| **LightGBM** | `causal_temporal` (154) | `cap_125` | 14.91 ± 1.16 | 11.20 ± 1.19 | 0.850 | 370.0 ± 92.6 |
| **Random Forest** | `causal_temporal` (154) | `cap_125` | 16.30 ± 0.96 | 12.18 ± 0.94 | 0.821 | 477.4 ± 85.3 |
| **Ridge (`alpha=10`)** | `causal_temporal` (154) | `cap_125` | 19.12 ± 0.64 | 15.70 ± 0.55 | 0.755 | 667.3 ± 72.3 |
| **Linear Regression** | `causal_temporal` (154) | `cap_125` | 19.15 ± 0.64 | 15.71 ± 0.59 | 0.754 | 677.2 ± 72.0 |
| **XGBoost** | `snapshot` (19) | `cap_125` | 20.99 ± 0.71 | 16.16 ± 0.43 | 0.704 | 1,148.7 ± 140.5 |
| **Mean Baseline** | — | `cap_125` | 40.34 ± 1.66 | 34.07 ± 2.11 | -0.090 | 20,178.8 ± 2,101.4 |
| **Random Forest** | `causal_temporal` (154) | `uncapped` | **24.88 ± 1.70** | 16.79 ± 1.43 | **0.582** | **42,084.5 ± 51,779.3** |
| **LightGBM** | `causal_temporal` (154) | `uncapped` | 25.00 ± 2.01 | **16.48 ± 1.14** | 0.578 | 90,438.9 ± 93,054.9 |
| **XGBoost** | `causal_temporal` (154) | `uncapped` | 25.88 ± 1.52 | 17.04 ± 1.71 | 0.550 | 65,412.6 ± 44,406.5 |

### B. Stage 2B — Cross-Dataset Benchmarks (`per_engine_truncated_N`, Pooled OOF, `cap_125`, Uncapped Eval Truth)

`FD001` rows are frozen Stage 1/2A references; `FD002`–`FD004` are Stage 2B benchmarks across 5 truncation-seed draws:

| Subset ($N$) | Model | Feature Mode | RMSE ± $\sigma$ | MAE | $R^2$ | Mean PHM08 $\bar{S}$ | Total PHM08 $S_N$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** *(ref, 100)* | **LSTM** | `seq_baselined` | **12.30 ± 0.78** | **9.02** | **0.899** | **2.59** | **258.7** |
| FD001 *(ref, 100)* | XGBoost | `causal_temporal` | 14.73 ± 0.95 | 11.15 | 0.853 | 3.56 | 355.8 |
| FD001 *(ref, 100)* | LightGBM | `causal_temporal` | 14.91 ± 1.16 | 11.20 | 0.850 | 3.70 | 370.0 |
| FD001 *(ref, 100)* | LSTM | `seq_raw` | 18.67 ± 1.03 | 14.22 | 0.765 | 7.70 | 770.4 |
| **FD002** (260) | **LSTM** | `seq_baselined` | **13.74 ± 0.38** | **9.98** | **0.870** | **3.71** | **965.0** |
| FD002 (260) | XGBoost | `causal_temporal` | 14.95 ± 0.45 | 11.15 | 0.847 | 4.09 | 1,063.2 |
| FD002 (260) | LightGBM | `causal_temporal` | 15.21 ± 0.60 | 11.30 | 0.841 | 4.29 | 1,115.5 |
| FD002 (260) | LSTM | `seq_raw` | 18.56 ± 0.68 | 13.99 | 0.763 | 10.29 | 2,676.1 |
| **FD003** (100) | **LSTM** | `seq_baselined` | **12.66 ± 1.79** | **8.99** | **0.892** | 3.08 | 307.6 |
| FD003 (100) | XGBoost | `causal_temporal` | 13.93 ± 1.86 | 10.33 | 0.869 | **2.95** | **294.9** |
| FD003 (100) | LightGBM | `causal_temporal` | 13.97 ± 1.66 | 10.37 | 0.868 | 3.06 | 306.3 |
| FD003 (100) | LSTM | `seq_raw` | 19.33 ± 1.70 | 14.40 | 0.750 | 8.72 | 872.3 |
| **FD004** (249) | **LSTM** | `seq_baselined` | **14.36 ± 0.50** | **10.26** | **0.864** | **4.10** | **1,021.6** |
| FD004 (249) | LightGBM | `causal_temporal` | 15.74 ± 0.55 | 11.70 | 0.836 | 4.99 | 1,243.1 |
| FD004 (249) | XGBoost | `causal_temporal` | 15.94 ± 0.65 | 11.86 | 0.832 | 5.12 | 1,276.0 |
| FD004 (249) | LSTM | `seq_raw` | 19.02 ± 0.80 | 14.43 | 0.760 | 9.31 | 2,317.6 |

### C. Stage 3A — Engine-Disjoint Validation (`capped_125` Primary)

Engine counts (`fit / cal / val`): **FD001** `60 / 20 / 20` · **FD002** `156 / 52 / 52` · **FD003** `60 / 20 / 20` · **FD004** `149 / 50 / 50`.

#### Retrospective Life-Fraction & Fixed-Cycle Checkpoint RMSE

| Subset | Model | 50% | 70% | 90% | Cycle 30 | Cycle 60 | Cycle 90 | Cycle 120 | Per-Engine Trunc. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | **LSTM** / XGBoost | **16.10** / 17.54 | **5.81** / 9.17 | **2.36** / 5.08 | 5.08 / **4.19** | **11.59** / 11.92 | 14.87 / **14.42** | **7.02** / 11.73 | **12.15** / 14.37 |
| **FD002** | **LSTM** / XGBoost | **17.78** / 21.39 | **9.83** / 14.40 | **3.04** / 4.81 | 7.53 / **5.36** | **13.15** / 14.35 | **18.25** / 21.05 | **11.70** / 15.29 | **13.33** / 15.54 |
| **FD003** | **LSTM** / XGBoost | **17.95** / 20.15 | **10.69** / 14.84 | **3.60** / 5.09 | **0.97** / 1.94 | **9.89** / 10.53 | **16.80** / 19.17 | **11.08** / 11.85 | **9.08** / 15.42 |
| **FD004** | **LSTM** / LightGBM | **16.39** / 18.22 | **14.13** / 19.17 | **7.34** / 8.99 | 4.02 / **2.56** | **9.80** / 10.27 | **17.13** / 18.31 | **12.20** / 17.23 | **13.61** / 17.74 |

#### Validation Conformal Uncertainty (`LSTM`, `capped_125`, PICP / MPIW)

Calibrated once per dataset on `per_engine_truncated` (`n_cal = 20, 52, 20, 50`). Life-fraction coverage is diagnostic only:

| Subset ($n_{\text{cal}}$) | Method | Conf. | $q$ | 50% PICP (MPIW) | 70% PICP (MPIW) | 90% PICP (MPIW) | Per-Engine Trunc. PICP (MPIW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** (20) | Standard | 90% / 95% | 11.09 / 38.33 | 0.55 (22.18) / 1.00 (76.65) | 0.90 (22.18) / 1.00 (76.65) | 1.00 (22.18) / 1.00 (60.38) | 0.85 (22.09) / 0.95 (74.12) |
| **FD001** (20) | Normalized | 90% / 95% | 5.93 / 14.36 | 0.85 (65.53) / 0.90 (148.04) | 0.95 (32.21) / 1.00 (76.41) | 1.00 (19.33) / 1.00 (42.75) | 0.90 (44.89) / 0.95 (95.90) |
| **FD002** (52) | Standard | 90% / 95% | 33.55 / 36.62 | 0.90 (67.11) / 0.98 (73.24) | 1.00 (67.11) / 1.00 (73.24) | 1.00 (54.34) / 1.00 (57.43) | 0.92 (65.09) / 0.96 (70.56) |
| **FD002** (52) | Normalized | 90% / 95% | 6.92 / 16.64 | 0.73 (58.59) / 0.88 (128.85) | 0.85 (39.68) / 1.00 (89.22) | 0.98 (24.81) / 1.00 (49.84) | 0.87 (36.42) / 0.94 (81.74) |
| **FD003** (20) | Standard | 90% / 95% | 18.54 / 30.04 | 0.70 (37.07) / 0.85 (60.07) | 1.00 (37.07) / 1.00 (60.07) | 1.00 (36.78) / 1.00 (53.64) | 0.95 (36.80) / 1.00 (58.90) |
| **FD003** (20) | Normalized | 90% / 95% | 3.52 / 5.35 | 0.70 (31.32) / 0.75 (46.85) | 0.55 (27.25) / 0.80 (41.44) | 0.90 (15.53) / 1.00 (23.47) | 0.80 (27.85) / 1.00 (42.22) |
| **FD004** (50) | Standard | 90% / 95% | 17.29 / 18.04 | 0.76 (34.58) / 0.76 (36.08) | 0.84 (34.58) / 0.86 (36.08) | 0.98 (33.92) / 0.98 (35.21) | 0.82 (34.25) / 0.84 (35.69) |
| **FD004** (50) | Normalized | 90% / 95% | 8.69 / 16.46 | 0.86 (50.28) / 0.94 (92.01) | 0.96 (76.66) / 1.00 (130.10) | 1.00 (41.09) / 1.00 (65.76) | 0.90 (59.65) / 0.96 (101.23) |

### D. Stage 3B — Official NASA C-MAPSS Test Evaluation

#### Primary Capped-125 Official Test Results

| Dataset ($n_{\text{test}}$) | Model | RMSE | MAE | $R^2$ | PHM08 Total | PHM08 Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** (100) | LSTM | 11.57 | 7.88 | 0.917 | 248.84 | 2.49 |
| **FD001** (100) | **XGBoost** | **11.01** | **7.84** | **0.924** | **168.59** | **1.69** |
| **FD002** (259) | LSTM | 12.40 | **7.89** | 0.917 | 732.53 | 2.83 |
| **FD002** (259) | **XGBoost** | **11.83** | 8.37 | **0.924** | **598.47** | **2.31** |
| **FD003** (100) | **LSTM** | **11.27** | **7.71** | **0.917** | 247.09 | 2.47 |
| **FD003** (100) | XGBoost | 11.97 | 8.59 | 0.907 | **244.23** | **2.44** |
| **FD004** (248) | **LSTM** | **11.02** | **7.27** | **0.934** | **675.18** | **2.72** |
| **FD004** (248) | LightGBM | 12.54 | 8.26 | 0.915 | 844.33 | 3.40 |

#### Secondary Uncapped Official Test Results

| Dataset ($n_{\text{test}}$) | Model | Uncapped RMSE | Uncapped MAE | Uncapped $R^2$ | Uncapped PHM08 Total | Uncapped PHM08 Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** (100) | LSTM | 12.90 | **8.88** | 0.904 | 292.38 | 2.92 |
| **FD001** (100) | **XGBoost** | **12.31** | 8.89 | **0.912** | **195.56** | **1.96** |
| **FD002** (259) | **LSTM** | **24.48** | **15.38** | **0.793** | 8,692.64 | 33.56 |
| **FD002** (259) | XGBoost | 25.00 | 15.85 | 0.784 | **6,664.97** | **25.73** |
| **FD003** (100) | **LSTM** | **12.87** | **9.27** | **0.903** | **282.83** | **2.83** |
| **FD003** (100) | XGBoost | 13.66 | 10.13 | 0.891 | 285.58 | 2.86 |
| **FD004** (248) | **LSTM** | **23.88** | **15.90** | **0.808** | **3,448.60** | **13.91** |
| **FD004** (248) | LightGBM | 25.06 | 16.84 | 0.789 | 4,153.53 | 16.75 |

#### Empirical Official-Test Uncertainty Coverage (`capped_125`)

| Dataset ($n_{\text{cal}}$) | Model | Method | 90% PICP (MPIW) | 95% PICP (MPIW) |
| :--- | :--- | :--- | :---: | :---: |
| **FD001** (20) | LSTM | Standard / Normalized | 0.750 (22.02) / 0.850 (40.88) | 0.980 (71.72) / 0.960 (90.70) |
| **FD001** (20) | XGBoost | Standard / Normalized | 0.900 (35.47) / 0.960 (57.03) | 0.960 (52.33) / 1.000 (83.47) |
| **FD002** (52) | LSTM | Standard / Normalized | 0.965 (62.62) / 0.853 (36.17) | 0.973 (67.95) / 0.958 (79.15) |
| **FD002** (52) | XGBoost | Standard / Normalized | 0.946 (46.97) / 0.954 (54.30) | 0.969 (55.33) / 0.992 (79.08) |
| **FD003** (20) | LSTM | Standard / Normalized | 0.890 (36.38) / 0.780 (24.47) | 0.960 (57.59) / 0.880 (36.81) |
| **FD003** (20) | XGBoost | Standard / Normalized | 0.780 (28.94) / 0.700 (20.01) | 0.830 (33.05) / 0.860 (32.66) |
| **FD004** (50) | LSTM | Standard / Normalized | 0.903 (33.75) / 0.927 (50.62) | 0.911 (35.14) / 0.984 (87.14) |
| **FD004** (50) | LightGBM | Standard / Normalized | 0.899 (40.82) / 0.859 (35.24) | 0.960 (51.76) / 0.948 (53.77) |

---

## 7. Scientific Findings and Limitations

- **LSTM does not outperform the tabular baseline on every dataset:** On the official test sets, **XGBoost** achieves lower `capped_125` RMSE on `FD001` (`11.01` vs `11.57`) and `FD002` (`11.83` vs `12.40`) and slightly lower PHM08 on `FD003` (`244.23` vs `247.09`). **LSTM** achieves lower `capped_125` RMSE on `FD003` (`11.27` vs `11.97`) and `FD004` (`11.02` vs `12.54`, a ~12.1% reduction over LightGBM). Model choice depends on operating conditions and fault complexity.
- **Standard vs. normalized conformal trade-offs:** Normalized conformal intervals scale with 3-seed ensemble spread, improving early-life (`50%`) validation coverage on `FD001` (`0.85` vs `0.55`) and `FD004` (`0.86` vs `0.76`) at the cost of wider intervals when ensemble disagreement is high.
- **Official-test coverage is empirical, not guaranteed:** Calibrators were fitted on the internal `per_engine_truncated` calibration distribution (`train_FD00*.txt`), whose RUL/truncation distribution differs from the official test sets. Several configurations under-cover on official test sets: at 90% (`FD001` Standard/Normalized LSTM `75.0%/85.0%`, `FD002` Normalized LSTM `85.3%`, `FD003` Standard/Normalized LSTM `89.0%/78.0%`, `FD003` XGBoost `78.0%/70.0%`, `FD004` Standard/Normalized LightGBM `89.9%/85.9%`) and at 95% (`FD003` Normalized LSTM `88.0%`, `FD004` Standard LSTM `91.1%`, `FD003` XGBoost `83.0%/86.0%`, `FD004` Normalized LightGBM `94.8%`).
- **Diagnostic-only checkpoint coverage:** Coverage reported at `50%`, `70%`, `90%` life-fraction and fixed-cycle (`30, 60, 90, 120`) checkpoints is diagnostic only, not a per-checkpoint conformal guarantee.
- **Small calibration sample sizes:** On `FD001` and `FD003` ($n_{\text{cal}} = 20$), the finite-sample 95% quantile corresponds to the calibration maximum ($\lceil 21 \times 0.95 \rceil = 20$), making 95% interval widths sensitive to a single outlier residual.
- **`cap_125` target limitation:** Training on `cap_125` labels limits the models' ability to distinguish true RUL values above `125` cycles, explaining higher uncapped RMSE on `FD002` (`24.48`) and `FD004` (`23.88`).
- **Benchmark scope:** All findings apply strictly to the simulated NASA C-MAPSS benchmark, not real-world aircraft deployment.

---

## 8. Visual Results

### Stage 3A — Engine-Disjoint Validation Checkpoints & Conformal UQ

![Stage 3A Checkpoint RMSE](reports/figures/stage3/01_stage3_checkpoint_rmse.png)

![Stage 3A UQ Coverage and Width](reports/figures/stage3/02_stage3_uq_coverage_and_width.png)

### Stage 3B — Official NASA C-MAPSS Test Set Evaluation

![Stage 3B Official Test RMSE](reports/figures/stage3/03_stage3_official_test_rmse.png)

![Stage 3B Official Test UQ Coverage](reports/figures/stage3/04_stage3_official_test_uq.png)

---

## 9. Repository Structure

```text
├── configs/                 # YAML configs for Stage 1, 2A, 2B, and Stage 3 evaluation
├── data/
│   ├── manifests/           # raw_checksums.json (SHA-256 / MD5 for all raw C-MAPSS files)
│   ├── processed/splits/    # Engine-disjoint CV & holdout split JSONs (FD001–FD004)
│   └── raw/                 # NASA C-MAPSS text files (gitignored; user-provided)
├── docs/                    # Protocol v1, literature review, EDA, Stage 1–3B reports
├── experiments/
│   ├── eda/                 # Phase 2 EDA JSON summary
│   ├── stage1/              # FD001 tabular CV, holdout, OOF, and error-analysis CSVs
│   ├── stage2a/             # FD001 LSTM CV, holdout, and Stage 1 comparison CSVs
│   ├── stage2b/             # FD002–FD004 cross-dataset CV, H3 ablation, and OOF CSVs
│   └── stage3/
│       ├── frozen/          # 44 frozen Stage 3A weights, preprocessors, splits, calibrators
│       ├── freeze_manifest.json
│       ├── test_eval_manifest.json
│       └── stage3_{val,test}_*.csv
├── reports/figures/         # EDA, Stage 1, Stage 2A, Stage 2B, and Stage 3 PNG figures
├── scripts/                 # CLI entry points (verify_data, EDA, Stage 1, 2A, 2B, 3A, 3B)
├── src/turboguard/
│   ├── data/                # Ingestion, schema validation, RUL capping, disjoint splits
│   ├── eda/                 # Exploratory data analysis
│   ├── evaluation/          # PHM08/regression metrics, causal checkpoints, split conformal UQ
│   ├── explain/             # SHAP attribution analysis
│   ├── features/            # Causal rolling/drift features, regime normalization, sequences
│   ├── models/              # PyTorch CausalLSTMNet wrapper & tabular model registry
│   └── pipelines/           # Reproducible Stage 1, 2A, 2B, 3A, and 3B orchestrators
└── tests/                   # 39 automated unit & integrity tests across all stages
```

---

## 10. Installation and Usage

### Requirements
- Python `>= 3.11` (verified on Python `3.14.5`)
- Dependencies defined in `pyproject.toml`: `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `pyyaml`, `xgboost`, `lightgbm`, `shap`, `torch`, `pytest`, `joblib`.

### Environment Setup

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[boosting,deep,dev]"
```

**Linux / macOS (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[boosting,deep,dev]"
```

### Dataset Acquisition
1. Download the NASA C-MAPSS Turbofan Engine Degradation Simulation dataset (e.g., Zenodo `15346912` / NASA Prognostics Data Repository).
2. Extract `train_FD001.txt`–`train_FD004.txt`, `test_FD001.txt`–`test_FD004.txt`, and `RUL_FD001.txt`–`RUL_FD004.txt` into `data/raw/`.
3. Verify raw checksums and schema:
   ```bash
   python scripts/verify_data.py
   ```

### Running Tests (Safe — Does Not Modify Frozen Artifacts)
```bash
pytest -v
```
To run only the fast Stage 3 freeze-integrity and official-test alignment checks:
```bash
pytest tests/test_stage3.py tests/test_stage3_part_b.py -v
```

### Training and Evaluation Pipelines
> **Warning:** Running `run_stage1_fd001.py`, `run_stage2a_lstm.py`, `run_stage2b_lstm.py`, or `run_stage3_prepare.py` will retrain models and overwrite existing CSVs or frozen artifacts in `experiments/`. Only run them if you intentionally want to regenerate experiments.

```bash
# Exploratory data analysis
python scripts/run_phase2_eda.py

# Stage 1 & Stage 2 benchmarks (retrains models)
python scripts/run_stage1_fd001.py
python scripts/run_stage2a_lstm.py
python scripts/run_stage2b_lstm.py --subset ALL --resume

# Stage 3 Part A (retrains & overwrites frozen artifacts — does NOT read official test labels)
python scripts/run_stage3_prepare.py --config configs/stage3_eval.yaml

# Stage 3 Part B (evaluates existing frozen artifacts on official test sets; no retraining)
python scripts/run_stage3_eval.py --config configs/stage3_eval.yaml
```

---

## 11. Reproducibility

- **Dataset checksums:** `data/manifests/raw_checksums.json` stores SHA-256 and MD5 hashes for every raw C-MAPSS file, verified automatically before training or evaluation.
- **Configuration & artifact hashes:** `experiments/stage3/freeze_manifest.json` records the Git commit (`45ad4b9`), SHA-256 hashes of all 6 YAML configs, `train_FD00*.txt` hashes, exact `fit_units` / `cal_units` / `val_units` IDs, and SHA-256 checksums for all 44 frozen artifacts.
- **Test-set separation:** `stage3_prepare.py` never imports `load_subset` or reads `test_FD00*.txt` / `RUL_FD00*.txt` (enforced by AST test in `tests/test_stage3.py`). `stage3_eval.py` verifies every checksum in `freeze_manifest.json` before evaluating official test sets and records outputs in `experiments/stage3/test_eval_manifest.json`.
- **Internal validation vs. official test:** Stage 3A metrics measure generalization across engine-disjoint splits of `train_FD00*.txt`; Stage 3B metrics measure one-shot generalization of the frozen pipeline to the untouched official NASA test sets.

---

## 12. License and Acknowledgements

- **Software License:** Original source code and documentation in this repository are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Ashiq Rahman`).
- **Dataset Notice:** The **NASA C-MAPSS** dataset (`Saxena, A., Goebel, K., Simon, D., & Eklund, N., 2008, Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation, PHM08`) is **not** covered by the MIT License and must be obtained and used in accordance with NASA's dataset terms. Third-party Python packages remain under their respective open-source licenses.

---

## 13. Future Work

- Evaluating generalization on independently sourced engine degradation datasets beyond C-MAPSS.
- Exploring continuous operating-envelope conditioning beyond discrete $K=6$ clustering.
- Investigating lifecycle-aware or conditional conformal calibration (e.g., Mondrian or local conformal methods) with larger calibration cohorts.
- Conducting independent external validation before any domain-specific deployment study.
- Comparing additional sequence architectures (e.g., Temporal Convolutional Networks or Transformers) under the same causal, engine-disjoint protocol.
