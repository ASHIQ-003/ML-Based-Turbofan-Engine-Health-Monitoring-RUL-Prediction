# Stage 2B Results — Cross-Dataset Generalization (`FD002`, `FD003`, `FD004`)

**TurbofanGuard Research Protocol v1.0 — Stage 2B**
Generated: 2026-11-30 | Datasets: C-MAPSS `FD001` (frozen reference), `FD002`, `FD003`, `FD004` | Framework: PyTorch (CPU), XGBoost, LightGBM

---

## 1. Experimental Setup

### 1.1 Research Questions

1. **Cross-Dataset Generalization:** Does the Stage 2A `seq_baselined` LSTM advantage over Stage 1 `causal_temporal` tree models (`XGBoost`, `LightGBM`) generalize beyond `FD001` to multi-regime (`FD002`, `FD004`) and dual-fault-mode (`FD003`, `FD004`) subsets?
2. **Feature Encoding vs. Architecture:** Does `seq_raw` LSTM continue to underperform `causal_temporal` tree models across all datasets, confirming that causal `init_drift` engineering is as critical as sequential modeling?
3. **Hypothesis H3 (Operating-Regime Normalization):** Does train-only operating-regime normalization (`KMeans`, $K=6$ on `[setting_1, setting_2, setting_3]` followed by per-regime sensor z-scoring) materially improve performance on multi-condition subsets (`FD002`, `FD004`)?

### 1.2 Dataset Characteristics & Preprocessing

| Subset | CV Engines | Holdout Val Engines | Operating Conditions | Fault Modes | Regime Norm (`K=6`) | Active Sensors | Dropped Constant/Regime Sensors |
|---|---|---|---|---|---|---|---|
| `FD001` *(frozen)* | 100 | 20 | 1 | 1 | `False` | 15 | `s1, s5, s10, s16, s18, s19` |
| `FD002` | 260 | 52 | 6 | 1 | `True` | 17 | `s1, s5, s18, s19` |
| `FD003` | 100 | 20 | 1 | 2 | `False` | 16 | `s1, s5, s16, s18, s19` |
| `FD004` | 249 | 50 | 6 | 2 | `True` | 17 | `s1, s5, s18, s19` |

- **LSTM Architecture & Training:** Identical to Stage 2A (`hidden_size=64`, `num_layers=2`, `dropout=0.20`, `seq_len=30`, `init_baseline_cycles=10`, `max_epochs=60`, `patience=10`, `early_stop_val_fraction=0.15`, `batch_size=256`, AdamW `lr=1e-3`).
- **Parameter Counts:**
  - `FD003`: `57,409` (`seq_raw`, 20 channels) / `61,505` (`seq_baselined`, 36 channels)
  - `FD002` & `FD004`: `57,665` (`seq_raw`, 21 channels) / `62,017` (`seq_baselined`, 38 channels)
- **Tabular Benchmarks:** Stage 1 `XGBoost` and `LightGBM` hyperparameters run on identical engine-disjoint splits and identical regime-normalization preprocessing (`causal_temporal` 164–174 features vs. `snapshot` 20–21 features, `cap_125`).
- **Anti-Leakage Guarantees:** Train-only `KMeans` + per-regime scalers, causal past-only `init_drift` (from first $\le 10$ cycles), engine-disjoint outer splits and inner early-stopping splits, and zero use of `RUL_FD00*.txt` or `test_FD00*.txt`. Verified by automated tests in `tests/test_stage2b_lstm.py`.
- **Evaluation Convention:** All predictions evaluated against **uncapped ground-truth RUL**. PHM08 asymmetric score uses Figure-9-aligned denominators (`early_denom=13.0`, `late_denom=10.0`). Primary ranking slice is pooled OOF `per_engine_truncated_N` across 5 truncation seeds `[42, 101, 202, 303, 404]`.

---

## 2. Cross-Dataset Primary Results — OOF `per_engine_truncated_N` (`cap_125`)

All values below are means across 5 truncation-seed draws on pooled out-of-fold predictions (`N = 100` for `FD001`/`FD003`, `N = 260` for `FD002`, `N = 249` for `FD004`).

| Subset | Rank | Model | Feature Mode | MAE | RMSE ± σ | R² | $\bar{S}$ | $S_N$ | Bias |
|---|---|---|---|---|---|---|---|---|---|
| **FD001** *(ref)* | **1** | **LSTM** | `seq_baselined` | **9.02** | **12.30 ± 0.78** | **0.899** | **2.59** | **258.7** | +0.01 |
| FD001 *(ref)* | 2 | XGBoost | `causal_temporal` | 11.15 | 14.73 ± 0.95 | 0.853 | 3.56 | 355.8 | -0.05 |
| FD001 *(ref)* | 3 | LightGBM | `causal_temporal` | 11.20 | 14.91 ± 1.16 | 0.850 | 3.70 | 370.0 | -0.22 |
| FD001 *(ref)* | 4 | LSTM | `seq_raw` | 14.22 | 18.67 ± 1.03 | 0.765 | 7.70 | 770.4 | -0.72 |
| **FD002** | **1** | **LSTM** | `seq_baselined` | **9.98** | **13.74 ± 0.38** | **0.870** | **3.71** | **965.0** | +0.49 |
| FD002 | 2 | XGBoost | `causal_temporal` | 11.15 | 14.95 ± 0.45 | 0.847 | 4.09 | 1063.2 | +0.94 |
| FD002 | 3 | LightGBM | `causal_temporal` | 11.30 | 15.21 ± 0.60 | 0.841 | 4.29 | 1115.5 | +0.89 |
| FD002 | 4 | LSTM | `seq_raw` | 13.99 | 18.56 ± 0.68 | 0.763 | 10.29 | 2676.1 | +2.27 |
| **FD003** | **1** | **LSTM** | `seq_baselined` | **8.99** | **12.66 ± 1.79** | **0.892** | 3.08 | 307.6 | -1.52 |
| FD003 | 2 | XGBoost | `causal_temporal` | 10.33 | 13.93 ± 1.86 | 0.869 | **2.95** | **294.9** | -0.76 |
| FD003 | 3 | LightGBM | `causal_temporal` | 10.37 | 13.97 ± 1.66 | 0.868 | 3.06 | 306.3 | -0.81 |
| FD003 | 4 | LSTM | `seq_raw` | 14.40 | 19.33 ± 1.70 | 0.750 | 8.72 | 872.3 | -0.05 |
| **FD004** | **1** | **LSTM** | `seq_baselined` | **10.26** | **14.36 ± 0.50** | **0.864** | **4.10** | **1021.6** | +0.30 |
| FD004 | 2 | LightGBM | `causal_temporal` | 11.70 | 15.74 ± 0.55 | 0.836 | 4.99 | 1243.1 | +0.38 |
| FD004 | 3 | XGBoost | `causal_temporal` | 11.86 | 15.94 ± 0.65 | 0.832 | 5.12 | 1276.0 | +0.59 |
| FD004 | 4 | LSTM | `seq_raw` | 14.43 | 19.02 ± 0.80 | 0.760 | 9.31 | 2317.6 | +2.26 |

> [!NOTE]
> Uncapped LSTM variants (`seq_baselined uncapped` and `seq_raw uncapped`) were also benchmarked across all subsets and consistently underperformed `cap_125` on `per_engine_truncated_N` (e.g., FD002 RMSE `24.35` / `28.65`, FD003 RMSE `32.75` / `40.95`, FD004 RMSE `28.28` / `35.44`). Snapshot tabular baselines (`cap_125`) similarly trailed `causal_temporal` (OOF RMSE `20.08–21.08` across FD002–FD004).

---

## 3. Five-Fold Cross-Validation — `rul_le_145` Trajectory Slice (`cap_125`)

| Subset | Model | Feature Mode | MAE ± σ | RMSE ± σ | R² | $\bar{S}$ ± σ |
|---|---|---|---|---|---|---|
| **FD002** | **LSTM** | `seq_baselined` | **9.53 ± 0.15** | **13.20 ± 0.23** | **0.902** | **3.05 ± 0.49** |
| FD002 | XGBoost | `causal_temporal` | 10.75 ± 0.29 | 14.63 ± 0.40 | 0.879 | 3.65 ± 0.19 |
| FD002 | LightGBM | `causal_temporal` | 10.82 ± 0.29 | 14.77 ± 0.38 | 0.877 | 3.81 ± 0.16 |
| FD002 | LSTM | `seq_raw` | 13.48 ± 0.94 | 18.15 ± 1.19 | 0.813 | 8.91 ± 2.70 |
| **FD003** | **LSTM** | `seq_baselined` | **8.61 ± 1.59** | **12.30 ± 2.28** | **0.913** | 2.94 ± 1.76 |
| FD003 | XGBoost | `causal_temporal` | 9.66 ± 0.98 | 13.41 ± 1.47 | 0.898 | **2.88 ± 0.77** |
| FD003 | LightGBM | `causal_temporal` | 9.70 ± 0.90 | 13.51 ± 1.37 | 0.896 | 2.97 ± 0.81 |
| FD003 | LSTM | `seq_raw` | 12.98 ± 1.18 | 17.99 ± 1.84 | 0.816 | 8.28 ± 2.63 |
| **FD004** | **LSTM** | `seq_baselined` | **10.12 ± 0.66** | **14.25 ± 0.89** | **0.885** | **4.10 ± 0.67** |
| FD004 | LightGBM | `causal_temporal` | 11.26 ± 0.49 | 15.41 ± 0.55 | 0.866 | 4.60 ± 0.77 |
| FD004 | XGBoost | `causal_temporal` | 11.38 ± 0.47 | 15.46 ± 0.48 | 0.865 | 4.59 ± 0.69 |
| FD004 | LSTM | `seq_raw` | 14.02 ± 0.59 | 18.65 ± 1.03 | 0.803 | 8.89 ± 1.56 |

---

## 4. Hypothesis H3 — Operating-Regime Normalization Ablation (`FD002`, `FD004`)

Evaluated on the Holdout validation split (`seed=42`, `cap_125`, `per_engine_truncated` slice):

| Subset | Model | Feature Mode | `regime_norm=False` RMSE ($\bar{S}$) | `regime_norm=True` RMSE ($\bar{S}$) | Δ RMSE |
|---|---|---|---|---|---|
| **FD002** | LSTM | `seq_baselined` | 16.63 (5.44) | **13.06 (3.57)** | **-3.56 (-21.4%)** |
| FD002 | LSTM | `seq_raw` | 22.30 (48.24) | **19.99 (29.76)** | -2.31 (-10.4%) |
| FD002 | XGBoost | `causal_temporal` | 19.88 (15.55) | **14.64 (4.02)** | **-5.24 (-26.4%)** |
| FD002 | LightGBM | `causal_temporal` | 20.47 (17.60) | **14.92 (3.84)** | **-5.55 (-27.1%)** |
| **FD004** | LSTM | `seq_baselined` | 25.47 (16.54) | **15.52 (7.06)** | **-9.95 (-39.1%)** |
| FD004 | LSTM | `seq_raw` | 25.45 (19.70) | **25.01 (18.60)** | -0.44 (-1.7%) |
| FD004 | XGBoost | `causal_temporal` | 25.99 (17.72) | **21.03 (9.64)** | -4.96 (-19.1%) |
| FD004 | LightGBM | `causal_temporal` | 25.22 (16.05) | **21.37 (10.56)** | -3.85 (-15.3%) |

**H3 Ablation Findings:**
- **H3 is strongly confirmed across both multi-condition datasets.** Regime normalization reduces RMSE by 15–39% for `seq_baselined` LSTM and `causal_temporal` tree models.
- **Synergy between regime normalization and `init_drift` on `FD004`:** Without regime normalization, `seq_baselined` (`25.47` RMSE) performs no better than `seq_raw` (`25.45` RMSE) on `FD004`, because an engine's initial 10 cycles can span different operating regimes and corrupt the baseline reference. Conversely, regime normalization on `seq_raw` alone yields only `-0.44` RMSE on `FD004` (`25.45 → 25.01`). Combining **both** (`use_regime_normalization=True` + `seq_baselined`) produces the `-9.95` RMSE drop (`25.47 → 15.52`).

---

## 5. Lifecycle Error Breakdown (Holdout `seed=42`, `cap_125`, RMSE)

| Subset | Bucket | LSTM (`seq_baselined`) | XGBoost (`causal_temporal`) | LightGBM (`causal_temporal`) | LSTM (`seq_raw`) |
|---|---|---|---|---|---|
| **FD002** | `0–30 (Critical)` | **4.04** | 5.18 | 5.13 | 5.80 |
| FD002 | `31–60 (Late)` | **9.30** | 15.48 | 15.20 | 21.79 |
| FD002 | `61–100 (Mid)` | 19.48 | **19.40** | 19.70 | 25.18 |
| **FD003** | `0–30 (Critical)` | **3.60** | 3.92 | 3.72 | 4.49 |
| FD003 | `31–60 (Late)` | **5.52** | 6.91 | 6.72 | 8.51 |
| FD003 | `61–100 (Mid)` | **12.11** | 14.09 | 13.88 | 22.10 |
| **FD004** | `0–30 (Critical)` | **6.39** | 6.40 | 7.02 | 9.95 |
| FD004 | `31–60 (Late)` | **11.45** | 16.85 | 16.93 | 20.85 |
| FD004 | `61–100 (Mid)` | **19.84** | 22.16 | 21.99 | 24.87 |

---

## 6. Key Scientific Findings & Failure Modes

1. **`seq_baselined` LSTM generalizes consistently across all four C-MAPSS subsets:**
   - Primary OOF `per_engine_truncated_N` RMSE: **12.30** (`FD001`), **13.74** (`FD002`), **12.66** (`FD003`), **14.36** (`FD004`), outperforming the best `causal_temporal` tree model by **1.21–2.43 RMSE points** across every dataset.
2. **Feature formulation matters as much as architecture:**
   - Across all 4 datasets, `seq_raw` LSTM (OOF RMSE `18.56–19.33`) is consistently **worse** than both `XGBoost` and `LightGBM` (`13.93–15.94`), proving that raw sequential modeling without causal engine-relative `init_drift` does not beat well-engineered tabular trees.
3. **Failure Modes & Nuances (Where `seq_baselined` Does Not Universally Dominate):**
   - **FD003 PHM08 Asymmetric Score:** While `seq_baselined` LSTM wins FD003 on RMSE (`12.66` vs. `13.93`) and MAE (`8.99` vs. `10.33`), **XGBoost achieves a slightly lower OOF PHM08 score** ($S_{100} = 294.9$, $\bar{S} = 2.95$ vs. LSTM $S_{100} = 307.6$, $\bar{S} = 3.08$) and higher variance across folds (`±1.79` RMSE) due to a small number of late over-predictions on dual-fault trajectories.
   - **FD002 Mid-Life (`61–100` cycles) Bucket:** On FD002 Holdout, `XGBoost` (`19.40` RMSE) matches `seq_baselined` LSTM (`19.48` RMSE) in the mid-life bucket; LSTM's largest gains occur in the `31–60` (`9.30` vs. `15.48`) and `0–30` (`4.04` vs. `5.18`) degradation windows.
   - **High-RUL Early Cycles (`>125`):** As expected under `cap_125`, all capped models systematically underpredict early-life cycles (`rul_gt_125` RMSE `72.5–123.1`), while uncapped models remain uncompetitive in the operational test range.

---

## 7. Limitations

- **Single-seed 5-fold CV:** Each CV fold ran with `seed=42` (multi-seed stability was verified on Holdout with seeds `42, 101, 202`).
- **Fixed `KMeans` regime count ($K=6$):** Chosen to match the 6 discrete C-MAPSS operating regimes; real-world fleets with continuous operating envelopes would require continuous conditioning or adaptive clustering.
- **No uncertainty quantification or early-lifecycle checkpointing yet:** Point predictions only; calibrated conformal/quantile intervals and early-cycle gating are deferred to Stage 3.
- **Official test sets (`test_FD00*.txt`, `RUL_FD00*.txt`) remain untouched.**

---

## 8. Generated Artifacts

- Cross-dataset summary: `experiments/stage2b/cross_dataset_comparison.csv`
- Cross-dataset figure: `reports/figures/stage2b/00_cross_dataset_comparison.png`
- Per-subset metrics, OOF draws, H3 ablation, lifecycle breakdowns, and summary JSONs: `experiments/stage2b/{fd002,fd003,fd004}/`
- Per-subset figures: `reports/figures/stage2b/{fd002,fd003,fd004}/`
- Experiment registry (`stage2b_cv5` rows appended): `experiments/registry.csv`
