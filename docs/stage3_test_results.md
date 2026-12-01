# Stage 3 Part B — Official NASA C-MAPSS Test Set Evaluation (Review Gate 3B)

> **Benchmark & Integrity Notice:** This report evaluates the **frozen Stage 3A models, preprocessors, and conformal calibrators** on the untouched official NASA C-MAPSS test sets (`test_FD001.txt`–`test_FD004.txt`, `RUL_FD001.txt`–`RUL_FD004.txt`). No retraining, refitting, hyperparameter tuning, or calibrator updates were performed. All 44 frozen artifact checksums in `experiments/stage3/freeze_manifest.json` were verified unchanged before and after evaluation. This remains a NASA C-MAPSS benchmark study, not a real-world engine deployment.

---

## 1. Official Test Set Point Metrics

Each official test engine is evaluated strictly at its **final observed cycle**, aligned by `unit_id` with `RUL_FD00*.txt` (`FD001`: 100 engines, `FD002`: 259, `FD003`: 100, `FD004`: 248).

### 1.1 Primary Evaluation: Capped-125 Targets ($\text{RUL}_{\text{target}} = \min(\text{RUL}_{\text{true}}, 125)$)

| Subset | $n_{\text{test}}$ | Model | RMSE | MAE | $R^2$ | PHM08 Total | PHM08 Mean | Late Pred. Rate |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | LSTM (`seq_baselined, cap_125`) | 11.57 | 7.88 | 0.917 | 248.84 | 2.49 | 0.560 |
| **FD001** | 100 | **XGBoost (`causal_temporal, cap_125`)** | **11.01** | **7.84** | **0.924** | **168.59** | **1.69** | 0.590 |
| **FD002** | 259 | LSTM (`seq_baselined, cap_125`) | 12.40 | **7.89** | 0.917 | 732.53 | 2.83 | 0.467 |
| **FD002** | 259 | **XGBoost (`causal_temporal, cap_125`)** | **11.83** | 8.37 | **0.924** | **598.47** | **2.31** | 0.405 |
| **FD003** | 100 | **LSTM (`seq_baselined, cap_125`)** | **11.27** | **7.71** | **0.917** | 247.09 | 2.47 | 0.440 |
| **FD003** | 100 | XGBoost (`causal_temporal, cap_125`) | 11.97 | 8.59 | 0.907 | **244.23** | **2.44** | 0.600 |
| **FD004** | 248 | **LSTM (`seq_baselined, cap_125`)** | **11.02** | **7.27** | **0.934** | **675.18** | **2.72** | 0.411 |
| **FD004** | 248 | LightGBM (`causal_temporal, cap_125`) | 12.54 | 8.26 | 0.915 | 844.33 | 3.40 | 0.508 |

*`Late Pred. Rate` is defined in `src/turboguard/evaluation/metrics.py` (`evaluate_predictions`) as `mean((y_pred - y_true) > 0.0)`: the fraction of evaluated engines whose predicted RUL strictly exceeds the target RUL (late failure prediction, penalized more heavily by PHM08).*

### 1.2 Secondary Evaluation: Uncapped Official Targets ($\text{RUL}_{\text{true}}$)

Both models were trained on `cap_125` targets, so they are not trained to distinguish true RUL values above 125 cycles. Inference enforces only a non-negativity floor (`np.clip(..., a_min=0.0, a_max=None)` in `stage3_eval.py`) and does **not** hard-clip outputs at `125` (38 official test predictions exceed `125`, up to `128.53`). Because of this capped training target rather than an enforced output ceiling, **FD002** and **FD004** — which contain a larger share of test engines truncated with true RUL $> 125$ — show substantially higher **uncapped** RMSE (`23.88–25.06` cycles) and uncapped PHM08 per engine (`13.91–33.56`) than their `capped_125` metrics (`11.02–12.54` RMSE; `2.31–3.40` PHM08 per engine). When comparing PHM08 across subsets, both total and per-engine mean (`PHM08 Mean`) should be inspected because test-set sizes differ (`100` vs `259` vs `248` engines):

| Subset | $n_{\text{test}}$ | Model | Uncapped RMSE | Uncapped MAE | Uncapped $R^2$ | Uncapped PHM08 Total | Uncapped PHM08 Mean |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 100 | LSTM (`seq_baselined, cap_125`) | 12.90 | **8.88** | 0.904 | 292.38 | 2.92 |
| **FD001** | 100 | **XGBoost (`causal_temporal, cap_125`)** | **12.31** | 8.89 | **0.912** | **195.56** | **1.96** |
| **FD002** | 259 | LSTM (`seq_baselined, cap_125`) | **24.48** | **15.38** | **0.793** | 8,692.64 | 33.56 |
| **FD002** | 259 | XGBoost (`causal_temporal, cap_125`) | 25.00 | 15.85 | 0.784 | **6,664.97** | **25.73** |
| **FD003** | 100 | **LSTM (`seq_baselined, cap_125`)** | **12.87** | **9.27** | **0.903** | **282.83** | **2.83** |
| **FD003** | 100 | XGBoost (`causal_temporal, cap_125`) | 13.66 | 10.13 | 0.891 | 285.58 | 2.86 |
| **FD004** | 248 | **LSTM (`seq_baselined, cap_125`)** | **23.88** | **15.90** | **0.808** | **3,448.60** | **13.91** |
| **FD004** | 248 | LightGBM (`causal_temporal, cap_125`) | 25.06 | 16.84 | 0.789 | 4,153.53 | 16.75 |

---

## 2. Empirical Official-Test Uncertainty Quantification

> [!IMPORTANT]
> **Empirical vs. formal conformal coverage:** Official-test PICP is an **empirical generalization result**, not a formal split-conformal guarantee. The frozen calibrators were calibrated on `per_engine_truncated` samples from `train_FD00*.txt` ($n_{\text{cal}} = 20, 52, 20, 50$), whose truncation and RUL distribution differs from the official C-MAPSS test sets. Lower bounds are clipped at `0.0` (`clip_lower_zero=True`); upper bounds are not clipped at `125`.

### 2.1 Capped-125 Official Test Coverage (PICP) & Width (MPIW)

| Subset ($n_{\text{cal}}$) | Model | Method | 90% $q$ | 90% PICP | 90% MPIW | 95% $q$ | 95% PICP | 95% MPIW |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** (20) | LSTM | Standard | 11.09 | 0.750 | 22.02 | 38.33 | 0.980 | 71.72 |
| **FD001** (20) | LSTM | Normalized | 5.93 | 0.850 | 40.88 | 14.36 | 0.960 | 90.70 |
| **FD001** (20) | XGBoost | Standard | 18.17 | 0.900 | 35.47 | 27.35 | 0.960 | 52.33 |
| **FD001** (20) | XGBoost | Normalized | 18.17 | 0.960 | 57.03 | 27.35 | 1.000 | 83.47 |
| **FD002** (52) | LSTM | Standard | 33.55 | 0.965 | 62.62 | 36.62 | 0.973 | 67.95 |
| **FD002** (52) | LSTM | Normalized | 6.92 | 0.853 | 36.17 | 16.64 | 0.958 | 79.15 |
| **FD002** (52) | XGBoost | Standard | 24.88 | 0.946 | 46.97 | 29.62 | 0.969 | 55.33 |
| **FD002** (52) | XGBoost | Normalized | 19.59 | 0.954 | 54.30 | 29.62 | 0.992 | 79.08 |
| **FD003** (20) | LSTM | Standard | 18.54 | 0.890 | 36.38 | 30.04 | 0.960 | 57.59 |
| **FD003** (20) | LSTM | Normalized | 3.52 | 0.780 | 24.47 | 5.35 | 0.880 | 36.81 |
| **FD003** (20) | XGBoost | Standard | 14.68 | 0.780 | 28.94 | 16.83 | 0.830 | 33.05 |
| **FD003** (20) | XGBoost | Normalized | 7.03 | 0.700 | 20.01 | 11.59 | 0.860 | 32.66 |
| **FD004** (50) | LSTM | Standard | 17.29 | 0.903 | 33.75 | 18.04 | 0.911 | 35.14 |
| **FD004** (50) | LSTM | Normalized | 8.69 | 0.927 | 50.62 | 16.46 | 0.984 | 87.14 |
| **FD004** (50) | LightGBM | Standard | 21.03 | 0.899 | 40.82 | 27.02 | 0.960 | 51.76 |
| **FD004** (50) | LightGBM | Normalized | 12.16 | 0.859 | 35.24 | 18.89 | 0.948 | 53.77 |

*(Full uncapped UQ rows are recorded in `experiments/stage3/stage3_test_uq_metrics.csv`.)*

---

## 3. Comparison with Stage 3A Validation (`per_engine_truncated`, `capped_125`)

| Subset | Model | Stage 3A Val RMSE | Official Test RMSE | Stage 3A Val 95% Std PICP | Official Test 95% Std PICP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FD001** | LSTM / XGBoost | 12.15 / 14.37 | 11.57 / **11.01** | 0.950 / 0.900 | 0.980 / 0.960 |
| **FD002** | LSTM / XGBoost | 13.33 / 15.54 | 12.40 / **11.83** | 0.962 / 0.904 | 0.973 / 0.969 |
| **FD003** | LSTM / XGBoost | **9.08** / 15.42 | **11.27** / 11.97 | 1.000 / 0.700 | 0.960 / 0.830 |
| **FD004** | LSTM / LightGBM | **13.61** / 17.74 | **11.02** / 12.54 | 0.840 / 0.880 | 0.911 / 0.960 |

### Key Takeaways Answering the Three Review Questions
1. **Does the LSTM advantage hold on official test sets?**
   - **No — LSTM does not beat the tabular baseline on every subset.** Performance depends on dataset complexity:
     - **FD004 (6 regimes, 2 fault modes):** LSTM improves `capped_125` RMSE by ~12.1% over LightGBM (`11.02` vs `12.54`) and reduces mean PHM08 from `3.40` to `2.72` per engine (`675.18` vs `844.33` total).
     - **FD003 (1 regime, 2 fault modes):** LSTM wins on `capped_125` RMSE (`11.27` vs `11.97`) and MAE (`7.71` vs `8.59`), while XGBoost has a slightly lower PHM08 score (`244.23` total / `2.44` mean vs `247.09` total / `2.47` mean).
     - **FD001 & FD002 (1 fault mode):** Frozen **XGBoost** outperforms LSTM on `capped_125` RMSE (`11.01` vs `11.57` on FD001; `11.83` vs `12.40` on FD002) and mean PHM08 (`1.69` vs `2.49` on FD001; `2.31` vs `2.83` on FD002), while LSTM retains lower MAE on FD002 (`7.89` vs `8.37`). Freezing the LSTM at 60% of training engines (`fit_fraction=0.60`) also gave it fewer training trajectories than Stage 2B's 80% CV folds.
2. **Do predictions remain useful across all four operating conditions?**
   - **Yes:** Across both single-regime (`FD001`, `FD003`) and 6-regime (`FD002`, `FD004`) subsets, frozen LSTM `capped_125` RMSE stays within `11.02–12.40` cycles ($R^2 = 0.917\text{–}0.934$; mean PHM08 `2.47–2.83`), confirming that train-only regime normalization generalizes to unseen official test engines. However, because models are trained on `cap_125` labels (without learning to extrapolate above 125), uncapped RMSE is higher on FD002 and FD004 (`24.48` and `23.88`).
3. **How well do internally calibrated intervals perform on unseen official test engines?**
   - **Mixed — universal 95% or 90% conformal coverage is NOT achieved on the official test sets.** Several configurations under-cover their nominal levels due to calibration-to-test distribution shift and small calibration sample sizes ($n_{\text{cal}} = 20$ on FD001/FD003):
     - **Under-covering at 90% nominal (LSTM):** FD001 Standard (`75.0%`), FD001 Normalized (`85.0%`), FD002 Normalized (`85.3%`), FD003 Standard (`89.0%`), and FD003 Normalized (`78.0%`); (**Tabular:** FD003 Standard XGBoost `78.0%`, FD003 Normalized XGBoost `70.0%`, FD004 Standard LightGBM `89.9%`, and FD004 Normalized LightGBM `85.9%`).
     - **Under-covering at 95% nominal (LSTM):** FD003 Normalized (`88.0%`) and FD004 Standard (`91.1%`); (**Tabular:** FD003 Standard XGBoost `83.0%`, FD003 Normalized XGBoost `86.0%`, and FD004 Normalized LightGBM `94.8%`).
     - Meanwhile, FD001/FD002/FD003 Standard LSTM (`98.0%`, `97.3%`, `96.0%`) and FD001/FD002/FD004 Normalized LSTM (`96.0%`, `95.8%`, `98.4%`) meet or exceed 95% empirically. These results reinforce that internal validation calibration does not automatically guarantee target coverage under test-set distribution shift.

---

## 4. Reproducibility & Verification

- **Test Evaluation Manifest:** `experiments/stage3/test_eval_manifest.json`
- **Freeze Manifest Integrity:** `freeze_manifest.json` (`84f01398eee1369355958fff8f2269b3d9c81838770ad9e6f67df6c15f09d536`) — all 44 frozen artifacts verified unchanged.
- **Outputs:** `experiments/stage3/stage3_test_metrics.csv`, `experiments/stage3/stage3_test_uq_metrics.csv`, `experiments/stage3/stage3_test_predictions.csv`, `reports/figures/stage3/03_stage3_official_test_rmse.png`, `reports/figures/stage3/04_stage3_official_test_uq.png`.
- **Verification Tests:** 17/17 tests passed (`test_stage3.py`, `test_stage3_part_b.py`, `test_rul_and_splits.py`, `test_metrics.py`, `test_ingest_and_checksums.py`), confirming checksum integrity, test-label alignment, and zero retraining.
