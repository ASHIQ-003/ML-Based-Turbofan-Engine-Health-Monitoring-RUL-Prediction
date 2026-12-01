# Stage 3 Part A — Frozen Validation Checkpoints & Conformal UQ Results (Review Gate 3A)

> **Scope & Benchmark Disclaimer:** All results in this report are from a **NASA C-MAPSS benchmark study** (`FD001`–`FD004`) evaluated strictly on an engine-disjoint validation partition carved from `train_FD00*.txt`. **No official test files (`test_FD00*.txt`, `RUL_FD00*.txt`) were read or accessed in Part A.** This is not a real-world engine deployment or live sensor validation study.

---

## 1. Experimental Protocol & Frozen Architecture

### 1.1 Three-Way Engine-Disjoint Partitioning
Each dataset's training trajectories (`train_FD00*.txt`) were partitioned at the **engine (`unit_id`) level** using `split_seed: 42` (`60% fit / 20% cal / 20% val`):

| Subset | Total Train Engines | Fit Engines ($n_{\text{fit}}$) | Calibration Engines ($n_{\text{cal}}$) | Validation Engines ($n_{\text{val}}$) | Tabular Comparator | Regime Normalization |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **FD001** | 100 | 60 | 20 | 20 | `xgboost` | No |
| **FD002** | 260 | 156 | 52 | 52 | `xgboost` | Yes (6 regimes) |
| **FD003** | 100 | 60 | 20 | 20 | `xgboost` | No |
| **FD004** | 249 | 149 | 50 | 50 | `lightgbm` | Yes (6 regimes) |

- **Strict isolation:** Preprocessing (`FoldPreprocessor` / `SequencePreprocessor`), hyperparameter configs (frozen from Stage 2B), and model weights (3-seed ensembles: `42, 101, 202`) were fit **only on Fit engines**.
- **Conformal calibration isolation:** Calibration engines ($n_{\text{cal}} \ge 20 \ge 19$ on all subsets, satisfying the minimum sample requirement for finite 95% split-conformal quantiles) never participated in model fitting or preprocessing fitting.
- **Validation isolation:** Validation engines remained completely separate from both Fit and Calibration engines.

### 1.2 Target Consistency (`cap_125` Primary)
Because the frozen Stage 2B LSTM (`seq_baselined, cap_125`) and tabular comparators (`causal_temporal, cap_125`) are trained on capped RUL targets:
$$\text{RUL}_{\text{target}} = \min(T_{\max} - t_{\text{ckpt}}, 125)$$
primary checkpoint metrics are evaluated against **capped-125 targets**. Uncapped metrics are also recorded in `experiments/stage3/stage3_val_checkpoint_metrics.csv` and explicitly labeled `uncapped`.

---

## 2. Retrospective Life-Fraction Checkpoint Evaluation (`capped_125` Primary)

> [!NOTE]
> Life-fraction checkpoints (`50%`, `70%`, `90%` of $T_{\max}$) are **retrospective evaluation checkpoints**: actual $T_{\max}$ is used only to determine the physical truncation point and target RUL, and is **never exposed** to the model or preprocessor. Trajectories are physically truncated before feature transformation and inference.

| Subset | Model | 50% RMSE | 50% MAE | 50% PHM08 | 70% RMSE | 70% MAE | 70% PHM08 | 90% RMSE | 90% MAE | 90% PHM08 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | **LSTM (`seq_baselined, cap_125`)** | **16.10** | **12.51** | **94.40** | **5.81** | **4.74** | **11.94** | **2.36** | **1.94** | **4.29** |
| **FD001** | XGBoost (`causal_temporal, cap_125`) | 17.54 | 15.11 | 96.32 | 9.17 | 8.25 | 23.25 | 5.08 | 3.97 | 9.64 |
| **FD002** | **LSTM (`seq_baselined, cap_125`)** | **17.78** | **14.25** | **331.82** | **9.83** | **8.28** | **76.40** | **3.04** | **2.43** | **13.70** |
| **FD002** | XGBoost (`causal_temporal, cap_125`) | 21.39 | 18.24 | 433.13 | 14.40 | 11.48 | 199.31 | 4.81 | 3.53 | 24.21 |
| **FD003** | **LSTM (`seq_baselined, cap_125`)** | **17.95** | **12.74** | **129.95** | **10.69** | **9.52** | **32.59** | **3.60** | **3.21** | **6.87** |
| **FD003** | XGBoost (`causal_temporal, cap_125`) | 20.15 | 13.95 | 216.15 | 14.84 | 11.06 | 61.77 | 5.09 | 4.21 | 9.99 |
| **FD004** | **LSTM (`seq_baselined, cap_125`)** | **16.39** | **12.32** | 339.29 | **14.13** | **9.36** | **233.66** | **7.34** | **5.36** | **42.43** |
| **FD004** | LightGBM (`causal_temporal, cap_125`) | 18.22 | 13.46 | **338.50** | 19.17 | 14.54 | 610.36 | 8.99 | 6.27 | 98.46 |

- Across all four subsets (`FD001`–`FD004`) and all three life-fraction checkpoints (`50%`, `70%`, `90%`), the frozen **LSTM (`seq_baselined, cap_125`)** outperforms its frozen tabular comparator on capped-125 RMSE and MAE.
- Error drops sharply as engines approach failure (`50%` -> `70%` -> `90%`): for example, FD001 LSTM RMSE improves from `16.10` (`50%`) to `5.81` (`70%`) to `2.36` (`90%`).
- At `70%` and `90%`, capped-125 and uncapped metrics are identical on FD001, FD002, and FD004 (and nearly identical on FD003 at `70%`: `10.69` vs `10.79`), whereas at `50%` some engines still have true RUL above 125 (e.g., FD003 `50%` uncapped LSTM RMSE is `37.58` vs `17.95` capped-125).

---

## 3. Operationally Interpretable Fixed-Cycle Checkpoints (`capped_125` Primary)

Fixed operating-cycle checkpoints (`cycle_30`, `cycle_60`, `cycle_90`, `cycle_120`) evaluate engines at observable runtime horizons without using $T_{\max}$ to pick the cutoff:

| Subset | Model | Cycle 30 RMSE (MAE) | Cycle 60 RMSE (MAE) | Cycle 90 RMSE (MAE) | Cycle 120 RMSE (MAE) | Per-Engine Trunc. RMSE (MAE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** | **LSTM** | 5.08 (2.98) | **11.59** (8.64) | 14.87 (10.82) | **7.02** (5.23) | **12.15** (7.66) |
| **FD001** | XGBoost | **4.19** (3.10) | 11.92 (9.43) | **14.42** (12.68) | 11.73 (8.48) | 14.37 (10.91) |
| **FD002** | **LSTM** | 7.53 (3.47) | **13.15** (8.93) | **18.25** (13.70) | **11.70** (9.16) | **13.33** (8.87) |
| **FD002** | XGBoost | **5.36** (3.13) | 14.35 (10.81) | 21.05 (17.47) | 15.29 (11.58) | 15.54 (11.64) |
| **FD003** | **LSTM** | **0.97** (0.69) | **9.89** (5.82) | **16.80** (11.35) | **11.08** (7.79) | **9.08** (7.25) |
| **FD003** | XGBoost | 1.94 (1.45) | 10.53 (7.35) | 19.17 (12.87) | 11.85 (8.56) | 15.42 (11.94) |
| **FD004** | **LSTM** | 4.02 (2.64) | **9.80** (5.54) | **17.13** (11.07) | **12.20** (8.63) | **13.61** (9.32) |
| **FD004** | LightGBM | **2.56** (1.51) | 10.27 (6.52) | 18.31 (12.70) | 17.23 (12.87) | 17.74 (12.84) |

- At `cycle_30`, most validation engines have true uncapped RUL well above 125 (so `capped_125` target is saturated at 125, giving low capped RMSEs `0.97–7.53`, while uncapped RMSEs are `63.44–121.64` because `cap_125` models cannot predict above 125).
- By `cycle_120` and on the `per_engine_truncated` benchmark (matching test-like truncation), LSTM achieves substantially lower RMSE than the tabular comparators on every subset (`7.02` vs `11.73` on FD001; `11.70` vs `15.29` on FD002; `11.08` vs `11.85` on FD003; `12.20` vs `17.23` on FD004).

---

## 4. Split-Conformal Uncertainty Quantification (`capped_125`)

Conformal quantiles were calibrated using the finite-sample $n+1$ rule $\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil / n_{\text{cal}}$ on one `per_engine_truncated` point per Calibration engine (RUL $\in [7, 145]$). All datasets have $n_{\text{cal}} \ge 20 \ge 19$, yielding finite quantiles at both 90% and 95% confidence.

> [!IMPORTANT]
> **Calibration scope & interval clipping:**
> - **Target distribution:** Each dataset uses a single `per_engine_truncated` calibrator. Standard split-conformal marginal coverage guarantees ($1-\alpha$) apply to the `per_engine_truncated` evaluation distribution under exchangeability. Coverage reported at `50%`, `70%`, `90%` life-fraction and fixed-cycle (`cycle_30..120`) checkpoints is **empirical/diagnostic only** and does not carry a formal per-checkpoint conformal guarantee.
> - **Clipping:** Prediction interval lower bounds are clipped at `0.0` (`clip_lower_zero=True`), while upper bounds are **not** clipped at `125` (even though the RUL target is capped at `125`). Near failure (e.g., `90%` checkpoint), $\hat{y} - q < 0$ clips the lower bound to `0.0`, which causes standard conformal MPIW to be smaller than $2q$.

### 4.1 LSTM (`seq_baselined, cap_125`) — PICP & MPIW by Dataset and Checkpoint

#### Standard Split Conformal (`scale = 1.0`)

| Subset ($n_{\text{cal}}$) | Conf. | Quantile $q$ | 50% PICP (MPIW) | 70% PICP (MPIW) | 90% PICP (MPIW) | Cycle 60 PICP (MPIW) | Cycle 120 PICP (MPIW) | Per-Engine Trunc. PICP (MPIW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** (20) | 90% | 11.09 | 0.55 (22.18) | 0.90 (22.18) | 1.00 (22.18) | 0.60 (22.18) | 0.95 (22.18) | 0.85 (22.09) |
| **FD001** (20) | 95% | 38.33 | 1.00 (76.65) | 1.00 (76.65) | 1.00 (60.38) | 1.00 (76.65) | 1.00 (75.67) | 0.95 (74.12) |
| **FD002** (52) | 90% | 33.55 | 0.90 (67.11) | 1.00 (67.11) | 1.00 (54.34) | 0.96 (67.11) | 1.00 (66.52) | 0.92 (65.09) |
| **FD002** (52) | 95% | 36.62 | 0.98 (73.24) | 1.00 (73.24) | 1.00 (57.43) | 0.98 (73.24) | 1.00 (72.43) | 0.96 (70.56) |
| **FD003** (20) | 90% | 18.54 | 0.70 (37.07) | 1.00 (37.07) | 1.00 (36.78) | 0.90 (37.07) | 0.95 (37.07) | 0.95 (36.80) |
| **FD003** (20) | 95% | 30.04 | 0.85 (60.07) | 1.00 (60.07) | 1.00 (53.64) | 1.00 (60.07) | 0.95 (60.07) | 1.00 (58.90) |
| **FD004** (50) | 90% | 17.29 | 0.76 (34.58) | 0.84 (34.58) | 0.98 (33.92) | 0.90 (34.58) | 0.88 (34.58) | 0.82 (34.25) |
| **FD004** (50) | 95% | 18.04 | 0.76 (36.08) | 0.86 (36.08) | 0.98 (35.21) | 0.90 (36.08) | 0.90 (36.08) | 0.84 (35.69) |

#### Normalized Split Conformal (`scale = max(ensemble_std, 1.0)`)

| Subset ($n_{\text{cal}}$) | Conf. | Quantile $q$ | 50% PICP (MPIW) | 70% PICP (MPIW) | 90% PICP (MPIW) | Cycle 60 PICP (MPIW) | Cycle 120 PICP (MPIW) | Per-Engine Trunc. PICP (MPIW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** (20) | 90% | 5.93 | 0.85 (65.53) | 0.95 (32.21) | 1.00 (19.33) | 0.95 (56.83) | 0.85 (40.17) | 0.90 (44.89) |
| **FD001** (20) | 95% | 14.36 | 0.90 (148.04) | 1.00 (76.41) | 1.00 (42.75) | 0.95 (119.68) | 1.00 (94.50) | 0.95 (95.90) |
| **FD002** (52) | 90% | 6.92 | 0.73 (58.59) | 0.85 (39.68) | 0.98 (24.81) | 0.81 (36.80) | 0.90 (54.48) | 0.87 (36.42) |
| **FD002** (52) | 95% | 16.64 | 0.88 (128.85) | 1.00 (89.22) | 1.00 (49.84) | 0.92 (83.43) | 1.00 (118.73) | 0.94 (81.74) |
| **FD003** (20) | 90% | 3.52 | 0.70 (31.32) | 0.55 (27.25) | 0.90 (15.53) | 0.80 (15.22) | 0.80 (32.68) | 0.80 (27.85) |
| **FD003** (20) | 95% | 5.35 | 0.75 (46.85) | 0.80 (41.44) | 1.00 (23.47) | 0.80 (23.14) | 0.90 (49.36) | 1.00 (42.22) |
| **FD004** (50) | 90% | 8.69 | 0.86 (50.28) | 0.96 (76.66) | 1.00 (41.09) | 0.92 (33.18) | 0.94 (54.10) | 0.90 (59.65) |
| **FD004** (50) | 95% | 16.46 | 0.94 (92.01) | 1.00 (130.10) | 1.00 (65.76) | 0.98 (62.42) | 1.00 (97.27) | 0.96 (101.23) |

### 4.2 Tabular Comparators (`per_engine_truncated` Summary, `capped_125`)
Full per-checkpoint tabular UQ rows are stored in `experiments/stage3/stage3_val_uq_metrics.csv`. On `per_engine_truncated`:
- **FD001 XGBoost:** Standard 90% PICP `0.80` (MPIW `36.05`), 95% PICP `0.90` (MPIW `53.47`); Normalized 90% PICP `0.85` (MPIW `57.66`), 95% PICP `0.95` (MPIW `81.58`).
- **FD002 XGBoost:** Standard 90% PICP `0.865` (MPIW `48.97`), 95% PICP `0.904` (MPIW `57.99`); Normalized 90% PICP `0.885` (MPIW `62.11`), 95% PICP `0.981` (MPIW `89.41`).
- **FD003 XGBoost:** Standard 90% PICP `0.70` (MPIW `29.32`), 95% PICP `0.70` (MPIW `33.52`); Normalized 90% PICP `0.70` (MPIW `28.62`), 95% PICP `0.85` (MPIW `47.03`).
- **FD004 LightGBM:** Standard 90% PICP `0.74` (MPIW `41.42`), 95% PICP `0.88` (MPIW `52.83`); Normalized 90% PICP `0.78` (MPIW `39.60`), 95% PICP `0.86` (MPIW `59.80`).

---

## 5. Reproducibility & Freeze Manifest

- **Manifest:** `experiments/stage3/freeze_manifest.json`
- **Git commit at freeze:** `45ad4b92c69f880b9fa8045a973c685ca9ea8ff2`
- **Config SHA-256:** Recorded for `stage3_eval.yaml`, `stage1_fd001.yaml`, `stage2a_fd001_lstm.yaml`, `stage2b_fd002_lstm.yaml`, `stage2b_fd003_lstm.yaml`, `stage2b_fd004_lstm.yaml`.
- **Raw train SHA-256:** Recorded for `train_FD001.txt`–`train_FD004.txt` (no test or RUL files hashed or read).
- **Frozen artifacts (`experiments/stage3/frozen/fd00{1..4}/`):** 44 files total (3 LSTM weight/meta pairs, 3 tabular joblib models, `conformal_calibrators.json`, `split_engines.json` per subset), all SHA-256 checksummed in `freeze_manifest.json` and verified reloadable by `tests/test_stage3.py`.
- **Figures:** `reports/figures/stage3/01_stage3_checkpoint_rmse.png`, `reports/figures/stage3/02_stage3_uq_coverage_and_width.png`.

---

## 6. Limitations & Methodological Notes

1. **Conformal calibration scope (calibration vs. diagnostic checkpoint coverage):**
   - A single `per_engine_truncated` calibrator is fit per `(subset, model_role, method)` using **one** residual score per calibration engine sampled from the `per_engine_truncated` distribution (no pooling across checkpoints).
   - Consequently, the standard split-conformal marginal coverage interpretation ($1 - \alpha$) applies strictly to the `per_engine_truncated` target distribution under exchangeability.
   - Empirical coverage reported at retrospective life-fraction checkpoints (`50%`, `70%`, `90%`) and fixed-cycle checkpoints (`30`, `60`, `90`, `120`) is **diagnostic only** and must not be interpreted as guaranteed conformal coverage at those shifted checkpoint distributions (for example, `50%` standard 90% PICP drops to `0.55`–`0.76` on FD001/FD003/FD004 due to higher early-life error variance). Normalized conformal mitigates this on FD001 (`0.85`) and FD004 (`0.86`) by scaling intervals with 3-seed ensemble spread, at the expense of wider intervals when ensemble disagreement is high.
2. **Prediction interval clipping (`MPIW < 2q`):**
   - Interval lower bounds are clipped at zero (`clip_lower_zero=True`: $\max(\hat{y} - \text{half\_width}, 0)$), whereas upper bounds are **not** clipped at `125` ($\hat{y} + \text{half\_width}$), even though the RUL evaluation target is capped at `125`.
   - Whenever $\hat{y} - q < 0$ (most prominently near failure at the `90%` life-fraction checkpoint), clipping the lower bound to zero reduces interval width to $\hat{y} + q < 2q$ (e.g., FD001 95% standard conformal at `90%` life fraction has $q = 38.33$, nominal $2q = 76.65$, and realized `MPIW = 60.38`).
3. **Calibration sample size ($n_{\text{cal}} = 20$ on FD001/FD003):** While $n_{\text{cal}} = 20 \ge 19$ produces a finite 95% quantile, it corresponds to the sample maximum ($\lceil 21 \times 0.95 \rceil = 20$), making 95% intervals sensitive to the single largest calibration residual (e.g., FD001 LSTM standard 95% quantile jumps from `11.09` at 90% to `38.33` at 95%).
4. **Tabular normalized conformal floor:** On FD001 (`xgboost`), the 3-seed ensemble standard deviation on calibration points fell below `scale_floor = 1.0`, causing normalized calibration quantiles to match standard quantiles (`18.17` / `27.35`), though test/val points with larger tree disagreement still expand.
5. **Capped-125 saturation at early cycles:** At `cycle_30`, nearly all engines have `actual_RUL > 125`, so `capped_125` targets have near-zero variance (`FD003` target range = `0`, leaving `PINAW` undefined/blank). Uncapped errors at `cycle_30` remain large (`63.44–121.64` RMSE) because `cap_125` models intentionally cap predictions near `125`.
6. **Single 60/20/20 split:** With `fit_fraction = 0.60`, the frozen LSTM models are trained on 60% of training engines (60 on FD001/FD003) rather than 80% as in Stage 2B 5-fold CV, which trades slightly higher validation variance for strict engine-disjoint calibration and validation isolation.

---

## 7. Automated Test Suite Verification

- Full suite (`pytest -v`): **36 / 36 tests passed** (including all 5 Stage 3 tests in `tests/test_stage3.py` covering 3-way disjoint splits & $n_{\text{cal}} \ge 19$, causal checkpoint truncation leakage prevention, finite-sample conformal quantile & calibration isolation, deterministic frozen LSTM save/reload, and AST verification that `stage3_prepare.py` never references official test/RUL files).
