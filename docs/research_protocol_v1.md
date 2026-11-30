# TurbofanGuard — Research Protocol v1.0

**Status:** Frozen Pre-Modeling Protocol (Phases 0–2 Foundation)  
**Random Seed:** `42` (plus multi-seed validation `[42, 101, 202]` during Stage 1/2 model evaluation)  
**Scope Mode:** Staged ML Research Pipeline (No web app, API, DB, or GenAI components)

---

## 1. Problem Definition & Scope Boundary
**Core Research Question:**  
> *How effectively do causal feature-engineered tabular models (Linear/Ridge Regression, Random Forest, XGBoost, LightGBM) and sequential deep models (LSTM) estimate turbofan engine Remaining Useful Life (RUL) across varying operating conditions (`FD001`–`FD004`), lifecycle observation stages, and fault modes—when evaluated under strict engine-disjoint anti-leakage controls, explainable attribution (SHAP), and calibrated uncertainty?*

**Out of Scope / Scientific Disclaimers:**
- C-MAPSS is a **simulated** turbofan degradation dataset (Saxena et al., 2008).
- Results establish algorithmic properties on simulated engine trajectories, **not** airworthiness or real-world commercial aircraft safety clearance.
- Primary task is **supervised regression** (`RUL` in operating cycles). Exploratory degradation and anomaly observations support RUL interpretation rather than replacing the primary regression target.

---

## 2. Verified Research Gap & Contributions
Grounded in `docs/literature_review.md` (18 peer-reviewed studies):
1. **Fair Leakage-Free Model Hierarchy:** Compare simple linear baselines, Random Forest, XGBoost, LightGBM, and LSTM on identical engine-disjoint splits and causal features—treating simpler models outperforming deep networks as a valid scientific finding.
2. **RUL Capping Sensitivity:** Empirically compare uncapped linear RUL ($y = T_{\text{end}} - t$) against piecewise capped RUL ($y_{\text{cap}} = \min(T_{\text{end}} - t, 125)$) rather than blindly adopting `125` without justification.
3. **Lifecycle Stage Audit (Stage 2):** Quantify prediction accuracy, late-prediction asymmetry, and SHAP attribution stability at 50%, 70%, and 90% engine lifecycle checkpoints.
4. **Regime Conditioning & Cross-Subset Generalization (Stage 2):** Separate single-condition/single-fault (`FD001`), multi-condition (`FD002`), multi-fault (`FD003`), and combined (`FD004`) performance, plus cross-subset transfer.
5. **Calibrated Uncertainty (Stage 2):** Wrap top models with quantile/conformal prediction intervals and audit empirical coverage (PICP) and interval width.

---

## 3. Research Hypotheses (Pre-Registered Before Model Training)

- **H1 (Nonlinearity & Causal Temporal Features):** Causal rolling statistics and trend slopes over past-only windows (`w` cycles) will substantially reduce validation RMSE and NASA asymmetric score compared to single-snapshot linear regression on `FD001`, because damage propagation `h(t)` is exponential and noisy per cycle.
- **H2 (Piecewise RUL Capping):** Piecewise capping at $R_{\max} = 125$ will yield lower validation RMSE and NASA score than uncapped training targets on `FD001`–`FD004` because early-life sensor measurements cannot reliably distinguish `RUL = 220` from `RUL = 160` amid initial wear ($e_0, f_0 \in [0.99, 1.0]$).
- **H3 (Regime Normalization Necessity):** On multi-condition subsets (`FD002`, `FD004`), condition-clustered normalization will improve tree and neural model accuracy more than hyperparameter complexity alone, because raw operating-regime shifts dominate sensor variance.
- **H4 (Early vs. Late Prediction Asymmetry):** Prediction error and interval width will be significantly larger at 50% lifecycle checkpoints than at 90% lifecycle checkpoints due to weak early fault signal-to-noise ratio.
- **H5 (Cross-Subset Domain Shift):** Models trained solely on `FD001` (1 regime, HPC fault) will degrade sharply on `FD002`/`FD004` (6 regimes / Fan+HPC faults), demonstrating limits of single-condition training.

---

## 4. Dataset Specification & Integrity Contract

### 4.1 Source & Archive Verification
- **Dataset:** NASA PCoE C-MAPSS Turbofan Engine Degradation Simulation (`CMAPSSData.zip`, Zenodo record `15346912`, DOI `10.5281/zenodo.15346912`).
- **Expected Archive MD5:** `79a22f36e80606c69d0e9e4da5bb2b7a` (verified exact match).
- **Immutability Rule:** `data/raw/` files are strictly read-only inputs. SHA-256 checksums for all files are recorded in `data/manifests/raw_checksums.json` and verified programmatically before every run.

### 4.2 Subset Matrix
| Subset | Train Engines | Test Engines | Operating Conditions | Fault Modes |
|---|---:|---:|---|---|
| `FD001` | 100 | 100 | 1 (Sea Level) | 1 (HPC Degradation) |
| `FD002` | 260 | 259 | 6 | 1 (HPC Degradation) |
| `FD003` | 100 | 100 | 1 (Sea Level) | 2 (HPC + Fan Degradation) |
| `FD004` | 249 | 248 | 6 | 2 (HPC + Fan Degradation) |

*(Empirical Audit Note: NASA's `readme.txt` lists `FD004` as 248 train / 249 test engines, whereas programmatic ingestion of the official Zenodo `CMAPSSData.zip` files confirms `train_FD004.txt` contains **249** trajectories (`61,249` rows) and `test_FD004.txt` / `RUL_FD004.txt` contain **248** trajectories (`41,214` rows).)*

### 4.3 Column Schema (26 Columns)
- **Identifiers:** `unit_id` (int), `cycle` (int)
- **Operational Settings:** `setting_1` (Altitude), `setting_2` (Mach), `setting_3` (TRA)
- **Sensors (`s1`–`s21`):** `T2, T24, T30, T50, P2, P15, P30, Nf, Nc, epr, Ps30, phi, NRf, NRc, BPR, farB, htBleed, Nf_dmd, PCNfR_dmd, W31, W32` (Table 2, Saxena et al., 2008).

---

## 5. Anti-Leakage & Validation Contract (Non-Negotiable)

1. **Engine-Disjoint Splitting:** Train and validation splits are partitioned strictly by `unit_id` (`80%` train units / `20%` validation units, plus 5-fold `GroupKFold` over `unit_id` for cross-validation). **Zero engine IDs may overlap** between train and validation.
2. **Official Test Set Isolation:** `test_FD00*.txt` and `RUL_FD00*.txt` are **strictly held out** from EDA feature selection decisions, scaler fitting, hyperparameter tuning, and early stopping. They are evaluated only once per frozen model configuration.
3. **Fit-on-Train-Only Preprocessing:** All scalers (`StandardScaler`, `MinMaxScaler`, regime-conditioned scalers), constant-sensor variance thresholds, and regime clustering centroids are fitted **exclusively on training engines** inside each fold and applied identically to validation/test engines.
4. **Strict Causality in Time-Series Features:** Rolling means, standard deviations, exponential moving averages, and lagged deltas at cycle $t$ may use **only** observations $\{t - w + 1, \dots, t\}$ from the **same** `unit_id` (zero cross-engine bleed, zero future-cycle leakage).

---

## 6. Target Formulation & Evaluation Metrics

### 6.1 RUL Target Definitions
For each training engine trajectory with maximum observed failure cycle $T_{\text{max}}$:
- **Uncapped RUL:** $\text{RUL}_{\text{raw}}(t) = T_{\text{max}} - t$
- **Piecewise Capped RUL ($R_{\max} = 125$):** $\text{RUL}_{\text{cap}}(t) = \min(T_{\text{max}} - t, 125)$

*Evaluation Note:* Even when a model is trained with capped labels ($R_{\max} = 125$), validation and official test performance will be reported against **both** the exact ground-truth RUL (standard for official test evaluation, since `RUL_FD00*.txt` contains uncapped true RUL ranging up to ~145–195) and capped diagnostic error where relevant, so comparisons remain 100% transparent.

### 6.2 Quantitative Metrics
Let $d_i = \hat{y}_i - y_i$ denote prediction error (Predicted RUL $-$ True RUL) across $N$ evaluated instances:
1. **MAE:** $\frac{1}{N}\sum_{i=1}^N |d_i|$ (average error in cycles)
2. **RMSE:** $\sqrt{\frac{1}{N}\sum_{i=1}^N d_i^2}$ (penalizes large errors)
3. **$R^2$:** Coefficient of determination (variance explained; never reported as "% accuracy")
4. **NASA Asymmetric Prognostic Score ($S$):**
   $$S = \sum_{i=1}^N s_i, \quad s_i = \begin{cases} \exp\left(-\frac{d_i}{13}\right) - 1, & d_i < 0 \quad (\text{early prediction}) \\ \exp\left(\frac{d_i}{10}\right) - 1, & d_i \ge 0 \quad (\text{late prediction}) \end{cases}$$
   *(Methodological Audit Note: Saxena et al. 2008 Eq. 11 swaps $a_1, a_2$ in text relative to Figure 9; Figure 9 and the PHM08 specification clearly enforce denominator $13$ for $d < 0$ and denominator $10$ for $d \ge 0$ so late predictions are penalized more heavily. We report both total $S$ and mean $\bar{S} = S/N$ plus Late Prediction Rate $\mathbb{P}(d_i > 0)$.)*

---

## 7. Staged Execution Plan

- **Current Milestone (Phases 0–2):**
  - Phase 0: Verified Literature Review (`docs/literature_review.md`)
  - Phase 1: Research Protocol v1.0 (this document)
  - Phase 2: Dataset checksums, ingestion/validation tests, engine-disjoint split & metric tests, and comprehensive EDA (`docs/eda_report.md` + figures)
- **Stage 1 (After Review Gate 1):**
  - Phase 3: Baseline models (`Linear Regression`, `Ridge`, `Random Forest`) on snapshot vs. causal rolling features, capped vs. uncapped RUL (`FD001` first, then `FD002`–`FD004` with regime normalization).
  - Phase 4A: Gradient boosting (`XGBoost`, `LightGBM`) + `SHAP` global/local sensor attribution + error analysis.
  - **Pause for User Review before Stage 2.**
- **Stage 2 (After Review Gate 2):**
  - Phase 4B: Sequential `LSTM` on identical engine-disjoint splits.
  - Phase 5: Early lifecycle checkpoints (50% / 70% / 90%), Conformal / Quantile Uncertainty Intervals (PICP & width), and Cross-Subset Generalization (`FD001`–`FD004`).
  - Phase 6–7: Untouched official test set evaluation & final research report.
