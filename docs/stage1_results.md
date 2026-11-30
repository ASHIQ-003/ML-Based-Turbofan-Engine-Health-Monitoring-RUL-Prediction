# Stage 1 Results — FD001 Core ML Benchmark, Audits & SHAP Explainability

**Project:** TurbofanGuard  
**Frozen Protocol:** [docs/research_protocol_v1.md](research_protocol_v1.md) (v1.0, unmodified)  
**Reproducible Config:** [configs/stage1_fd001.yaml](../configs/stage1_fd001.yaml)  
**Saved Metrics & Artifacts:** [experiments/stage1/](../experiments/stage1/) & [experiments/registry.csv](../experiments/registry.csv)  
**Test-Set Discipline:** The official test labels were excluded from model training and performance evaluation; their published target range (`7–145` cycles on `FD001`) informed the construction of the test-range-constrained validation diagnostics (`rul_le_145` and `per_engine_truncated*` bounded to `7 <= true_RUL <= 145`). Exact `test_FD001.txt` trajectories and `RUL_FD001.txt` labels remain excluded from fitting, hyperparameter tuning, and model selection prior to final evaluation. All Stage 1 metrics below come strictly from engine-disjoint validation (`data/processed/splits/FD001_splits.json`: 80/20 holdout across seeds `[42, 101, 202]` and 5-fold `GroupKFold` CV across all 100 training engines).

---

## 1. Experimental Setup, Evaluation Units & Anti-Leakage Verification

- **Engine-Disjoint Splits:** Zero `unit_id` overlap across holdout (`80` train / `20` val engines) and all 5 CV folds (`80` train / `20` val engines per fold).
- **Train-Only Preprocessing:** Within each split, [FoldPreprocessor](../src/turboguard/features/preprocessing.py) drops constant sensors strictly from the training fold (`['s1', 's5', 's10', 's16', 's18', 's19']`, retaining **15** active sensors), builds either `snapshot` (**19** features) or `causal_temporal` (**154** features: cycle + 3 settings + 15 raw sensors + causal rolling mean/std over `w ∈ {5, 15, 30}`, causal OLS slope over `w ∈ {15, 30}`, and causal `init_drift` relative to each engine's first $\le 10$ cycles), and fits `StandardScaler` on the training partition only.
- **Multi-Regime Readiness:** Regime-aware KMeans normalization is implemented and unit-tested inside `FoldPreprocessor` for Stage 2 (`FD002`/`FD004`), and kept disabled (`use_regime_normalization: false`) on single-regime `FD001`.
- **Distinguishing Evaluation Units:** Official C-MAPSS test evaluation provides **one final-observed-cycle prediction per engine** ($N=100$ truncated trajectories). To avoid conflating trajectory-wide validation with per-engine test scoring, we report **both**:
  1. **All-cycle trajectory slices** (`all_rows`, `rul_le_145`, `rul_le_50`, plus explicit high-RUL boundary slices `rul_le_125` vs. `rul_gt_125`) evaluated against **uncapped ground-truth RUL**.
  2. **Per-engine final-observed-cycle evaluation** (two distinct protocols, reconciled in Section 2.1b):
     - `per_engine_truncated` (`fd001_cv5_metrics.csv` / `fd001_cv5_summary.csv`): 20 unseen engines per CV fold (`5 folds x 20 engines = 100`), sampling one cutoff per engine within `observed_cycle >= 31` and `7 <= true_RUL <= 145` using `truncation_seed=42` independently inside each fold, then averaging the 5 fold-level metrics.
     - `per_engine_truncated_100` (`fd001_oof_per_engine_draws.csv` / `fd001_oof_per_engine_summary.csv`): pools all 100 unseen out-of-fold engine trajectories first, samples one cutoff per engine across all 100 units from a single RNG stream for each of 5 truncation seeds (`[42, 101, 202, 303, 404]`, producing **100 predictions per seed**), and averages the resulting 100-engine metrics across the 5 seeds.
     - `per_engine_terminal_t_max` / `per_engine_terminal_t_max_100` (1 prediction per engine at failure cycle $T_{\max}$, `true_RUL = 0`, zero target variance): **failure-boundary diagnostic check only**, not used for primary RUL model ranking.
- **Figure-9-Aligned PHM08 Scoring & Mean vs. Aggregate Distinction:** In Saxena et al. (2008), the printed Eq. (11) parameter assignment conflicts with the surrounding prose and Figure 9, which specify and depict asymmetric harsher penalties for **late** predictions ($d = \hat{y} - y \ge 0$). Our [metrics.py](../src/turboguard/evaluation/metrics.py) adopts the **Figure-9-aligned PHM08 scoring interpretation** (`early_denom = 13.0` for $d < 0$, `late_denom = 10.0` for $d \ge 0$). Furthermore, **aggregate PHM08 score** $S = \sum_{i=1}^N s_i$ scales directly with prediction count $N$ (so all-cycle trajectory sums over $N \approx 2,911$/fold are not directly comparable to conventional $N=100$ per-engine C-MAPSS sums), whereas **mean PHM08 score** $\bar{S} = S / N$ normalizes per prediction. Both $S$ and $\bar{S}$ are reported explicitly alongside $N$ in every table.

---

## 2. Model Comparison Tables (`FD001`, 5-Fold CV & Pooled OOF $N=100$ Engines)

### 2.1 Per-Engine Final-Observed-Cycle Benchmark (`per_engine_truncated_100`, Pooled OOF $N = 100$, 5 Truncation Draws)

This evaluation matches the official C-MAPSS evaluation unit (1 prediction per unseen engine) and $N=100$ aggregate PHM08 score scale without touching `test_FD001.txt`:

| Model | Features (`p`) | Target Cap | MAE (cycles) | RMSE (cycles) | $R^2$ | Mean PHM08 $\bar{S}$ | Aggregate PHM08 $S_{100}$ | Mean Bias | Late Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | `causal_temporal` (154) | `cap_125` | **11.15 ± 0.93** | **14.73 ± 0.95** | **0.853** | **3.56 ± 0.76** | **355.8 ± 75.6** | -0.05 | 53.8% |
| **LightGBM** | `causal_temporal` (154) | `cap_125` | 11.20 ± 1.19 | 14.91 ± 1.16 | 0.850 | 3.70 ± 0.93 | 370.0 ± 92.6 | -0.22 | 52.0% |
| **Random Forest** | `causal_temporal` (154) | `cap_125` | 12.18 ± 0.94 | 16.30 ± 0.96 | 0.821 | 4.77 ± 0.85 | 477.4 ± 85.3 | +0.07 | 53.2% |
| **Ridge (`alpha=10`)** | `causal_temporal` (154) | `cap_125` | 15.70 ± 0.55 | 19.12 ± 0.64 | 0.755 | 6.67 ± 0.72 | 667.3 ± 72.3 | +2.88 | 58.8% |
| **Linear Regression** | `causal_temporal` (154) | `cap_125` | 15.71 ± 0.59 | 19.15 ± 0.64 | 0.754 | 6.77 ± 0.72 | 677.2 ± 72.0 | +2.81 | 58.2% |
| **XGBoost** | `snapshot` (19) | `cap_125` | 16.16 ± 0.43 | 20.99 ± 0.71 | 0.704 | 11.49 ± 1.41 | 1,148.7 ± 140.5 | +0.82 | 51.0% |
| **LightGBM** | `snapshot` (19) | `cap_125` | 16.20 ± 0.57 | 21.01 ± 0.79 | 0.703 | 11.55 ± 1.19 | 1,154.9 ± 118.5 | +0.96 | 51.4% |
| **Random Forest** | `snapshot` (19) | `cap_125` | 16.30 ± 0.53 | 21.14 ± 0.63 | 0.700 | 11.11 ± 0.99 | 1,110.8 ± 98.9 | +0.86 | 52.4% |
| **Ridge (`alpha=10`)** | `snapshot` (19) | `cap_125` | 18.73 ± 0.90 | 23.42 ± 1.11 | 0.633 | 13.50 ± 2.57 | 1,350.0 ± 257.5 | +2.51 | 57.2% |
| **Mean Baseline** | — | `cap_125` | 34.07 ± 2.11 | 40.34 ± 1.66 | -0.090 | 201.79 ± 21.01 | 20,178.8 ± 2,101.4 | +10.75 | 58.0% |
| **Random Forest** | `causal_temporal` (154) | `uncapped` | 16.79 ± 1.43 | **24.88 ± 1.70** | **0.582** | **420.84 ± 517.79** | **42,084.5 ± 51,779.3** | +9.24 | 64.0% |
| **LightGBM** | `causal_temporal` (154) | `uncapped` | **16.48 ± 1.14** | 25.00 ± 2.01 | 0.578 | 904.39 ± 930.55 | 90,438.9 ± 93,054.9 | +8.65 | 60.8% |
| **XGBoost** | `causal_temporal` (154) | `uncapped` | 17.04 ± 1.71 | 25.88 ± 1.52 | 0.550 | 654.13 ± 444.07 | 65,412.6 ± 44,406.5 | +9.13 | 60.2% |
| **Mean Baseline** | — | `uncapped` | 40.99 ± 3.22 | 50.14 ± 2.78 | -0.692 | 1,590.55 ± 164.61 | 159,054.5 ± 16,460.7 | +31.73 | 74.0% |

*Diagnostic Only — Terminal Failure Cycle Check (`per_engine_terminal_t_max_100`, $N=100$ at $T_{\max}$ where true `RUL = 0` and target variance is zero, so $R^2 \equiv 0.0$):*  
Reported strictly as a failure-boundary diagnostic and **excluded from primary model ranking**: under `causal_temporal` (`cap_125`), `LightGBM` achieves `MAE = 1.76`, `RMSE = 2.36`, $S_{100} = 20.99$; `Random Forest` achieves `MAE = 2.00`, `RMSE = 2.27`, $S_{100} = 22.91$; `XGBoost` achieves `MAE = 2.04`, `RMSE = 2.61`, $S_{100} = 24.44$; and `Ridge` achieves `MAE = 1.00`, `RMSE = 3.43`, $S_{100} = 21.07$.

### 2.1b Per-Engine Truncation Reconciliation (`fd001_cv5_summary.csv` vs. `fd001_oof_per_engine_summary.csv`)

Both per-engine truncated tables are valid, distinct evaluations from different aggregation schemes and truncation RNG draws:

1. **Source 1 — Per-Fold CV Mean (`per_engine_truncated` in [fd001_cv5_metrics.csv](../experiments/stage1/fd001_cv5_metrics.csv) / [fd001_cv5_summary.csv](../experiments/stage1/fd001_cv5_summary.csv)):** Computes metrics separately inside each CV fold ($n = 20$ engines/fold, single truncation `seed=42` per fold), then averages across the 5 folds. Because `select_truncated_engine_indices` draws cutoffs from a fresh `default_rng(42)` on 20 sorted units inside each fold, the per-engine truncation cutoffs differ from drawing once across all 100 pooled units, and fold-averaged `RMSE`/`R²` differ nonlinearly from pooled `RMSE`/`R²`. Here ($n=20$/fold), `XGBoost` (`causal_temporal`, `cap_125`) scores `MAE = 10.06 ± 1.51`, `RMSE = 13.40 ± 1.96`, `R² = 0.875`, Mean PHM08 $\bar{S} = 2.67$ ($S_{20} = 53.45$/fold), `Mean Bias = +0.56`; `LightGBM` scores `MAE = 10.27`, `RMSE = 13.79`, `R² = 0.869`, $\bar{S} = 2.90$, `Bias = +0.37`; `Random Forest` scores `MAE = 11.65`, `RMSE = 14.81`, `R² = 0.849`, $\bar{S} = 3.35$, `Bias = +1.53`.
2. **Source 2 — Pooled OOF 5-Draw Summary (`per_engine_truncated_100` in [fd001_oof_per_engine_draws.csv](../experiments/stage1/fd001_oof_per_engine_draws.csv) / [fd001_oof_per_engine_summary.csv](../experiments/stage1/fd001_oof_per_engine_summary.csv)):** Pools all 100 unseen OOF engine trajectories first, draws **100 predictions per seed** across 5 independent truncation seeds (`42, 101, 202, 303, 404`), computes one 100-engine metric row per seed, and averages those 5 rows in Table 2.1 (`XGBoost`: `MAE = 11.15 ± 0.93`, `RMSE = 14.73 ± 0.95`, `R² = 0.853`, $\bar{S} = 3.56 ± 0.76$, $S_{100} = 355.8 ± 75.6$, `Bias = -0.05`).

**Individual Seed Breakdown (`per_engine_truncated_100`, $N=100$ predictions per seed, `causal_temporal` + `cap_125`, from [fd001_oof_per_engine_draws.csv](../experiments/stage1/fd001_oof_per_engine_draws.csv)):**

| Model | Truncation Seed (`N=100`) | MAE | RMSE | $R^2$ | Mean PHM08 $\bar{S}$ | Agg PHM08 $S_{100}$ | Mean Bias | Late Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | `42` | 9.94 | 13.73 | 0.860 | 3.55 | 354.94 | +1.85 | 58.0% |
| **XGBoost** | `101` | 12.05 | 15.87 | 0.823 | 4.61 | 460.50 | -0.06 | 52.0% |
| **XGBoost** | `202` | 12.00 | 15.54 | 0.838 | 3.91 | 391.15 | +0.43 | 54.0% |
| **XGBoost** | `303` | 10.49 | 13.91 | 0.886 | 2.64 | 264.25 | -1.35 | 53.0% |
| **XGBoost** | `404` | 11.27 | 14.61 | 0.860 | 3.08 | 308.32 | -1.11 | 52.0% |
| **LightGBM** | `42` | 9.31 | 13.31 | 0.869 | 3.31 | 330.60 | +1.33 | 57.0% |
| **LightGBM** | `101` | 12.10 | 15.99 | 0.820 | 5.08 | 508.21 | -0.26 | 50.0% |
| **LightGBM** | `202` | 12.27 | 16.05 | 0.828 | 4.15 | 415.30 | +0.19 | 51.0% |
| **LightGBM** | `303` | 10.91 | 14.29 | 0.880 | 2.74 | 273.81 | -1.47 | 51.0% |
| **LightGBM** | `404` | 11.41 | 14.90 | 0.854 | 3.22 | 321.95 | -0.92 | 51.0% |
| **Random Forest** | `42` | 10.74 | 15.16 | 0.830 | 5.47 | 546.91 | +2.41 | 61.0% |
| **Random Forest** | `101` | 13.11 | 17.57 | 0.783 | 5.68 | 567.74 | +0.04 | 55.0% |
| **Random Forest** | `202` | 12.69 | 16.79 | 0.811 | 4.77 | 477.39 | +0.43 | 53.0% |
| **Random Forest** | `303` | 11.78 | 15.57 | 0.858 | 3.57 | 356.72 | -1.71 | 51.0% |
| **Random Forest** | `404` | 12.56 | 16.42 | 0.823 | 4.38 | 438.03 | -0.82 | 46.0% |

*(Every seed in [fd001_oof_per_engine_draws.csv](../experiments/stage1/fd001_oof_per_engine_draws.csv) evaluates exactly $N=100$ engine predictions; Table 2.1 reports the unweighted mean ± sample std across those 5 seed-level $N=100$ evaluations, whereas [fd001_cv5_summary.csv](../experiments/stage1/fd001_cv5_summary.csv) `per_engine_truncated` reports the mean ± std across 5 fold-level $N=20$ evaluations under `seed=42`.)*

### 2.2 All-Cycle Trajectory Slices (5-Fold CV Across All 100 Engines, Uncapped Ground Truth)

Complete per-slice results are in [fd001_cv5_summary.csv](../experiments/stage1/fd001_cv5_summary.csv). Below are the `causal_temporal` vs. key `snapshot` models across `rul_le_145` ($N_{\text{fold}} \approx 2,910.6$) and `rul_le_50` ($N_{\text{fold}} = 1,020.0$):

| Model | Features | Target | `rul_le_145` MAE / RMSE / $R^2$ / Mean $\bar{S}$ (Agg $S_{\text{fold}}$) | `rul_le_50` MAE / RMSE / Mean $\bar{S}$ (Agg $S_{\text{fold}}$) |
|---|---|---|---|---|
| **XGBoost** | `causal_temporal` | `cap_125` | 9.97 / **13.63 ± 0.43** / **0.895** / **2.95** (8,594) | 4.23 / 6.10 / **0.76** (773) |
| **LightGBM** | `causal_temporal` | `cap_125` | **9.92** / 13.69 ± 0.54 / 0.894 / 2.99 (8,699) | **4.15** / **6.09** / 0.77 (788) |
| **Random Forest** | `causal_temporal` | `cap_125` | 10.97 / 14.85 ± 0.62 / 0.875 / 3.66 (10,648) | 5.16 / 7.65 / 1.21 (1,234) |
| **Ridge (`alpha=10`)** | `causal_temporal` | `cap_125` | 14.71 / 18.15 ± 1.20 / 0.813 / 5.78 (16,824) | 12.45 / 15.71 / 5.29 (5,392) |
| **XGBoost** | `snapshot` | `cap_125` | 14.85 / 19.65 ± 1.23 / 0.781 / 9.38 (27,303) | 9.95 / 15.17 / 8.03 (8,192) |
| **Random Forest** | `causal_temporal` | `uncapped` | 15.87 / **23.73 ± 2.06** / **0.680** / **205.16** (598,203) | 5.26 / 8.07 / 1.66 (1,697) |
| **LightGBM** | `causal_temporal` | `uncapped` | **15.51** / 23.91 ± 3.00 / 0.673 / 1,741.48 (5,081,717) | **4.65** / **6.74** / **0.94** (958) |
| **XGBoost** | `causal_temporal` | `uncapped` | 15.79 / 24.47 ± 3.45 / 0.656 / 1,032.20 (3,007,815) | 4.73 / 6.95 / 1.06 (1,077) |

![FD001 Model Comparison](../reports/figures/stage1/01_model_comparison_fd001.png)

---

## 3. High-RUL (`> 125`) Audit: Capped vs. Uncapped Target Trade-Off

Evaluating `rul_le_125` ($N_{\text{fold}} = 2,520.0$) separately from `rul_gt_125` ($N_{\text{fold}} = 1,606.2$, 38.9% of `FD001` training rows) and `all_rows` ($N_{\text{fold}} = 4,126.2$) exposes the exact structural trade-off of `cap_125`:

| Model (`causal_temporal`) | Target Cap | `rul_le_125` ($n=2,520$/fold) MAE / RMSE / $R^2$ / Mean $\bar{S}$ | `rul_gt_125` ($n=1,606.2$/fold) MAE / RMSE / Bias / Mean $\bar{S}$ | `all_rows` ($n=4,126.2$/fold) MAE / RMSE / $R^2$ / Mean $\bar{S}$ |
|---|---|---|---|---|
| **XGBoost** | `cap_125` | 8.52 / **11.91** / **0.893** / **2.62** | 59.16 / 72.29 / -59.16 / 203,704 | 28.23 / 46.05 / 0.553 / 79,180 |
| **LightGBM** | `cap_125` | **8.46** / 11.96 / 0.892 / 2.64 | 59.00 / 72.15 / -59.00 / 200,791 | 28.13 / 45.98 / 0.554 / 78,050 |
| **Random Forest** | `cap_125` | 9.48 / 13.09 / 0.870 / 3.26 | 60.18 / 73.01 / -60.18 / 193,008 | 29.22 / 46.69 / 0.540 / 75,030 |
| **Random Forest** | `uncapped` | 14.35 / **22.34** / 0.621 / **210.56** | **36.92** / **48.96** / -19.48 / **7,448** | 23.13 / **35.24** / **0.738** / **3,022** |
| **LightGBM** | `uncapped` | **13.74** / 22.16 / **0.625** / 1,909.89 | 37.81 / 50.12 / -18.10 / 16,586 | **23.11** / 35.82 / 0.729 / 7,607 |
| **XGBoost** | `uncapped` | 13.96 / 22.58 / 0.609 / 1,088.14 | 38.02 / 50.04 / -16.45 / 14,133 | 23.33 / 35.95 / 0.727 / 6,154 |

- **Why `cap_125` Fails Above 125:** In `rul_gt_125`, any `cap_125` model is mathematically prevented from predicting $> 125$, producing systematic early underprediction (`mean_bias = -59.0` to `-60.2` cycles across `rul_gt_125` and `-18.75` even in the `126–145` test-range subset on holdout). When aggregated over thousands of early plateau cycles (`all_rows`), exponential early penalties explode (`Mean PHM08 ≈ 78k–79k`).
- **Why `cap_125` Excels Below 125 (and on Truncated Per-Engine Evaluation):** In `rul_le_125` and on `per_engine_truncated_100` (where true RUL $\le 145$), `cap_125` reduces `XGBoost` RMSE from `25.88 → 14.73` (`-43%`) and cuts Aggregate PHM08 $S_{100}$ from `65,413 → 355.8` (**~184× lower**). Uncapped models try to fit indistinguishable healthy cycles above `125` and consequently suffer severe positive late-prediction bias (`+8.65` to `+9.24` cycles on `per_engine_truncated_100`).
- **Uncapped Model Ordering Finding:** Under `uncapped` targets, **`Random Forest` outperforms both `XGBoost` and `LightGBM`** on `RMSE` (`23.73` vs `23.91–24.47` on `rul_le_145`; `24.88` vs `25.00–25.88` on `per_engine_truncated_100`; `35.24` vs `35.82–35.95` on `all_rows`) and lowers PHM08 score by 2×–8×, because bagging dampens extreme late-prediction outliers.

![Capped vs Uncapped Residuals](../reports/figures/stage1/02_capped_vs_uncapped_residuals.png)

![Validation Engine Trajectories](../reports/figures/stage1/03_validation_trajectory_predictions.png)

---

## 4. Lifecycle Prediction Error Analysis (`FD001` Holdout)

![Error Analysis by Lifecycle Bucket](../reports/figures/stage1/06_error_analysis_by_rul_bucket.png)

From [fd001_error_by_lifecycle_bucket.csv](../experiments/stage1/fd001_error_by_lifecycle_bucket.csv) (`N = 4,070` rows across 20 holdout engines):

| True RUL Bucket (`n`) | `XGBoost (cap_125)` MAE / RMSE / Bias / PHM08 $\bar{S}$ | `Random Forest (uncapped)` MAE / RMSE / Bias / PHM08 $\bar{S}$ | `Ridge (cap_125)` MAE / RMSE / Bias / PHM08 $\bar{S}$ |
|---|---|---|---|
| `0–30 (Critical)` (`620`) | **2.95 / 3.97 / +1.34 / 0.37** | 3.05 / 4.24 / +2.13 / 0.42 | 10.17 / 13.12 / +4.76 / 3.28 |
| `31–60 (Late)` (`600`) | **6.63 / 9.12 / +3.50 / 1.52** | 8.84 / 12.72 / +6.56 / 4.97 | 16.35 / 20.03 / +15.12 / 9.46 |
| `61–100 (Mid)` (`800`) | 12.70 / 16.40 / +8.02 / 5.52 | 19.55 / 27.13 / +16.36 / 57.53 | **11.81 / 15.67** / +9.15 / 5.71 |
| `101–125 (Cap-Boundary)` (`500`) | **9.60 / 12.17 / -2.24 / 1.88** | 23.85 / 32.85 / +16.23 / 336.26 | 10.93 / 13.04 / -8.59 / 1.85 |
| `126–145 (High-RUL TestRange)` (`389`) | **18.77 / 21.45 / -18.75 / 5.03** | 25.79 / 33.10 / +11.65 / 184.44 | 23.25 / 25.32 / -23.20 / 6.88 |
| `>145 (High-RUL Early)` (`1,161`) | 67.25 / 73.40 / -67.25 / 2,339.7 | **32.75 / 38.44 / -22.19 / 46.22** | 70.20 / 75.95 / -70.20 / 3,759.1 |

- **Key Failure Modes:** In `RUL <= 145`, short-lived engines (`unit_id=77`, failure cycle `154`, `bias = +12.55`; `unit_id=91`, `135`, `bias = +11.58`; `unit_id=45`, `158`, `bias = +10.16`) incur positive late-prediction bias (`XGBoost cap_125`), whereas long-lived engines (`unit_id=84`, `267`, `bias = -9.01`; `unit_id=81`, `240`, `bias = -8.89`) incur negative early bias.

---

## 5. SHAP Explainability (`XGBoost` & `LightGBM`, `cap_125` Holdout)

> **Interpretability Boundary:** SHAP quantifies **model feature attribution** (how the trained tree ensembles allocate RUL prediction shifts across input features), **not** proof of physical causation; correlated gas-path sensors share statistical credit for downstream symptoms of HPC wear.

![SHAP Summary Beeswarm](../reports/figures/stage1/04_shap_summary_beeswarm.png)

![SHAP Sensor and Transform Attribution](../reports/figures/stage1/05_shap_sensor_and_transform_attribution.png)

- **Global Signal Attribution (`XGBoost` vs. `LightGBM` across 4,070 holdout rows):**
  - Top physical sensors by aggregated `|SHAP|` share: `s11 (Ps30)` **18.07% / 18.36%**, `s4 (T50)` **11.93% / 12.54%**, `s12 (phi)` **8.32% / 8.13%**, `s15 (BPR)` **7.00% / 6.48%**, vs. `cycle` **6.61% / 7.67%**. Over **92%** of model attribution rests on physical sensor signals rather than raw cycle count alone.
  - Top temporal transform families: `init_drift` **32.92% / 31.86%**, `rolling_mean_15` **15.02% / 14.27%**, `rolling_slope_30` **13.44% / 14.01%**, `rolling_mean_5` **11.54% / 13.31%**, vs. raw `snapshot` **6.02% / 5.76%**.
- **Local Attribution Audits (`XGBoost cap_125`, base value `86.96`):**
  - *Accurate failure (`unit_id=5`, cycle `269`, True=`0`, Pred=`0.0`):* Driven negative by `s11_init_drift` (`-14.79`), `s4_rmean_5` (`-9.22`), `s3_rmean_15` (`-5.00`), `s4_init_drift` (`-4.87`), `s12_init_drift` (`-4.03`).
  - *Worst late error (`unit_id=23`, cycle `97`, True=`71`, Pred=`119.35`, Err=`+48.35`):* Low `s11_init_drift` (`+6.75`), `s12_init_drift` (`+4.06`), `s4_rmean_5` (`+2.64`), and `s9_rstd_30` (`+2.62`) pushed predicted RUL toward the `125` plateau before rapid wear manifested.
  - *Worst early error (`unit_id=84`, cycle `126`, True=`141`, Pred=`91.63`, Err=`-49.37`):* High `cycle` (`-7.84`) plus `s9_init_drift` (`-4.60`), `s4_init_drift` (`-4.22`), and `s3_rmean_15` (`-3.41`) pulled the estimate down conservatively.

---

## 6. Conclusions & Readiness for Stage 2

- **Support for H1 (Scoped to `FD001`):** Hypothesis H1 is **supported by `FD001` validation evidence** across both all-cycle and per-engine truncated evaluations (`XGBoost cap_125` `per_engine_truncated_100` RMSE drops `20.99 → 14.73`, Aggregate PHM08 $S_{100}$ drops `1,148.7 → 355.8`). Generalization of H1 to multi-regime (`FD002`/`FD004`) and multi-fault (`FD003`/`FD004`) settings remains **untested** until Stage 2.
- **Automated Tests:** `14/14` passing (`pytest -v`), enforcing zero future-cycle leakage, train-only preprocessing invariance, regime-only sensor filtering, and per-engine truncation slice determinism.

**Stage 1 Closeout:** Stage 1 reporting reconciliations and PHM08/test-range documentation audits are complete; ready for Stage 2 sequential workstreams (`2A`: `FD001` LSTM, `2B`: `FD002`–`FD004`, `2C`: lifecycle checkpoints & cross-subset transfer, `2D`: uncertainty calibration).
