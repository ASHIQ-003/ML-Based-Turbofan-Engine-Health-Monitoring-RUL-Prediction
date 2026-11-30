# Phase 2 — Exploratory Data Analysis (EDA) Report

**Project:** TurbofanGuard  
**Source Data:** NASA C-MAPSS (`FD001`–`FD004`), SHA-256 verified via [data/manifests/raw_checksums.json](../data/manifests/raw_checksums.json)  
**Machine-Readable Summary:** [experiments/eda/phase2_eda_summary.json](../experiments/eda/phase2_eda_summary.json)  
**Strict Anti-Leakage Discipline:** All variance audits, operating-regime clustering, and sensor-to-RUL correlation diagnostics below were computed **strictly on training sets** (`train_FD00*.txt`). Official test trajectories (`test_FD00*.txt`) were inspected only for structural row/engine/cycle integrity and target RUL range awareness.

---

## 1. Data Integrity & Structural Audit (`FD001`–`FD004`)

| Subset | Train Rows | Train Engines | Test Rows | Test Engines | Missing / NaN | Duplicate `(unit_id, cycle)` | Non-Consecutive Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FD001` | 20,631 | 100 | 13,096 | 100 | 0 | 0 | 0 |
| `FD002` | 53,759 | 260 | 33,991 | 259 | 0 | 0 | 0 |
| `FD003` | 24,720 | 100 | 16,596 | 100 | 0 | 0 | 0 |
| `FD004` | 61,249 | 249 | 41,214 | 248 | 0 | 0 | 0 |

**Key Audit Finding (`FD004` Engine Count Discrepancy):**  
NASA's bundled `data/raw/readme.txt` reports `FD004` as `248 train / 249 test` trajectories. Programmatic inspection of the raw files shows the counts are swapped in `readme.txt`: `train_FD004.txt` actually contains **249** run-to-failure engines (`61,249` rows), and `test_FD004.txt` / `RUL_FD004.txt` contain **248** test engines (`41,214` rows). Our ingestion schema in `src/turboguard/config.py` and `docs/research_protocol_v1.md` explicitly records the verified actual counts.

### Lifecycle & Official Test Terminal RUL Distributions

| Subset | Train Cycles `[min, median, max]` (Mean ± SD) | Test Observed Cycles `[min, median, max]` | Test True Terminal RUL `[min, median, max]` (Mean ± SD) | Train Rows with `RUL > 125` |
|---|---|---|---|---:|
| `FD001` | `[128, 199.0, 362]` (206.31 ± 46.11) | `[31, 133.5, 303]` | `[7, 86.0, 145]` (75.52 ± 41.56) | 38.93% |
| `FD002` | `[128, 199.0, 378]` (206.77 ± 46.69) | `[21, 132.0, 367]` | `[6, 80.0, 194]` (81.19 ± 53.78) | 39.06% |
| `FD003` | `[145, 220.5, 525]` (247.20 ± 86.05) | `[38, 148.0, 475]` | `[6, 77.5, 145]` (75.32 ± 41.40) | 49.03% |
| `FD004` | `[128, 234.0, 543]` (245.98 ± 72.96) | `[19, 153.5, 486]` | `[6, 88.0, 195]` (86.55 ± 54.52) | 48.78% |

![Lifecycle and RUL Distributions](../reports/figures/eda/01_lifecycle_and_rul_distributions.png)

**Modeling Implication:**  
Nearly 39% of `FD001`/`FD002` training rows and ~49% of `FD003`/`FD004` training rows have uncapped `RUL > 125`, and official test terminal RUL values reach up to **145** (`FD001`/`FD003`) and **194–195** (`FD002`/`FD004`). Thus, while piecewise capping at `125` stabilizes early healthy training targets, test evaluations must still be audited honestly against the uncapped official ground truth (and we must explicitly compare `cap=125` vs. `cap=None` in Stage 1!).

---

## 2. Operating Regimes & Multi-Condition Confounding (`H3` Motivation)

![Operating Regimes Overview](../reports/figures/eda/02_operating_regimes_overview.png)

- **`FD001` & `FD003`:** Single operating condition centered around sea-level (`setting_1 ≈ 0.0`, `setting_2 ≈ 0.0`, `setting_3 = 100.0`).
- **`FD002` & `FD004`:** `KMeans(n_clusters=6)` cleanly recovers **6 tight flight regimes**:
  1. `(42.00, 0.84, 100.0)` (~25.0–25.1% of cycles)
  2. `(0.00, 0.00, 100.0)` (~15.0–15.1%)
  3. `(20.00, 0.70, 100.0)` (~14.8–15.1%)
  4. `(25.00, 0.62, 60.0)` (~14.9%)
  5. `(10.00, 0.25, 100.0)` (~15.1%)
  6. `(35.00, 0.84, 100.0)` (~15.0%)

### Constant & Non-Degrading Sensor Identification (`std < 1e-4`)

| Subset | Constant in Raw Units | Constant **Within Operating Regime** | Practical Consequence |
|---|---|---|---|
| `FD001` | `s1, s5, s10, s16, s18, s19` (6 sensors) | `s1, s5, s10, s16, s18, s19` (6 sensors; `s6` also near-flat `std=0.0014`) | Safe to drop those 6 zero-variance sensors in `FD001` |
| `FD002` | **None** (`[]`) | `s1, s5, s18, s19` (`std_within_regime = 0.0`) | Raw variance makes `s1, s5, s18, s19` look active, yet they reflect **only flight regime**, not degradation! |
| `FD003` | `s1, s5, s16, s18, s19` (5 sensors) | `s1, s5, s16, s18, s19` (5 sensors) | Note `s10 (epr)` becomes active (`std=0.0035`, `rho=-0.43`) when Fan fault is present! |
| `FD004` | **None** (`[]`) | `s1, s5, s18, s19` (`std_within_regime = 0.0`) | Same 4 ambient/command sensors (`T2, P2, Nf_dmd, PCNfR_dmd`) carry zero degradation signal within regimes |

![Sensor Correlations Before and After Regime Conditioning](../reports/figures/eda/04_sensor_rul_correlations_heatmap.png)

**Critical Finding for `FD002` & `FD004`:**  
In raw units on `FD002` and `FD004`, top sensors appear weakly correlated with RUL (e.g., `s11 (Ps30)` raw Spearman $\rho = -0.17$ on `FD002`, $\rho = -0.18$ on `FD004`; `s4 (T50)` raw $\rho = -0.17$). Once z-score normalized **within training operating regimes**, the hidden degradation signal jumps back to $\rho = -0.71$ (`s11` on `FD002`), $\rho = -0.73$ (`s11` on `FD004`), and $\rho = -0.68 / -0.69$ (`s4` on `FD002`/`FD004`). This provides direct empirical grounding for Hypothesis **H3**.

---

## 3. Sensor Degradation Behavior & Piecewise RUL Observability (`H1` & `H2` Motivation)

![FD001 Sensor Degradation Trajectories](../reports/figures/eda/03_fd001_sensor_degradation_trends.png)

On `FD001`, the top informative sensors by absolute Spearman correlation with uncapped RUL are:
- **`s11 (Ps30)`:** $\rho = -0.72$ (rises sharply toward failure)
- **`s4 (T50)`:** $\rho = -0.70$ (LPT outlet temperature rises)
- **`s12 (phi)`:** $\rho = +0.69$ (fuel-flow-to-Ps30 ratio drops)
- **`s7 (P30)`:** $\rho = +0.68$ (HPC outlet total pressure drops)
- **`s15 (BPR)`:** $\rho = -0.67$ (bypass ratio rises)
- **`s21 (W32)` / `s20 (W31)`:** $\rho = +0.66 / +0.65$ (coolant bleeds drop)

![Capped vs Uncapped RUL and Early Observability](../reports/figures/eda/06_rul_capping_and_early_observability.png)

Across the fleet lifecycle, mean absolute departure from the healthy early-life baseline (`cycles 1–20`) remains essentially flat near `0.78–0.82 SD` from `RUL = 240` down to `RUL ≈ 125`, then bends upward around `RUL ≈ 100` and accelerates steeply to `~3.35 SD` at failure (`RUL = 0`).  
This explains two core design choices in Research Protocol v1.0:
1. **Why causal rolling/trend features matter (`H1`):** Individual cycles carry noticeable snapshot overlap (IQR bands in Figure 03 overlap across adjacent lifecycle deciles early on), so smoothing and local slope estimation over past-only windows will help separate true degradation drift from cycle-level noise.
2. **Why `cap = 125` vs. uncapped must be compared (`H2`):** Above `RUL = 125`, sensor distributions are practically stationary, making exact linear RUL regression noisy without an upper plateau.

---

## 4. Fault-Mode Divergence: Single-Fault (`FD001`) vs. Dual-Fault (`FD003`) (`H5` Motivation)

![FD001 vs FD003 Fault Mode Divergence](../reports/figures/eda/05_fd001_vs_fd003_fault_mode_signatures.png)

Comparing late-life (`RUL <= 20`) minus healthy-life (`RUL >= 130`) standardized sensor shifts between `FD001` (HPC degradation only) and `FD003` (HPC + Fan degradation) uncovers a striking physical divergence:
- **Shared Core Temperature/Speed Signatures:** `s2 (T24)`, `s3 (T30)`, `s4 (T50)`, `s8 (Nf)`, `s9 (Nc)`, `s11 (Ps30)`, `s13 (NRf)`, `s14 (NRc)`, and `s17 (htBleed)` shift in the **same** positive direction in both subsets (`+1.2` to `+2.6 SD`).
- **Divergent Pressure / Flow Signatures:**
  - `s7 (P30)` and `s12 (phi)` shift **strongly negative** (`-2.3 SD`) under pure HPC degradation (`FD001`), yet average **positive** (`+1.15` to `+1.20 SD`) in `FD003` when Fan degradation trajectories mix in.
  - `s15 (BPR)` shifts `+2.28 SD` in `FD001` (`rho = -0.67`) yet averages near `0` net shift in `FD003` (`rho = -0.09`).
  - `s20 (W31)` and `s21 (W32)` drop `-2.2 SD` in `FD001` (`rho ≈ +0.65`) yet collapse to near zero net shift in `FD003` (`rho ≈ +0.09`).
  - `s10 (epr)` is completely constant in `FD001` (`0.0`), yet activates strongly (`+1.46 SD`, `rho = -0.43`) in `FD003`!

**Implication for Stage 1 & Stage 2:**  
Models trained solely on `FD001` that rely heavily on `s7`, `s12`, `s15`, `s20`, and `s21` will mis-predict Fan-fault trajectories on `FD003`/`FD004` (`H5`), whereas `s11`, `s4`, `s17`, `s3`, and `s2` offer more fault-invariant degradation cues—an exact hypothesis we will test with SHAP in Stage 1 and cross-subset transfer in Stage 2.

---

## 5. Readiness Gate for Stage 1

All Phase 0–2 prerequisites are verified and passing:
- Raw dataset integrity locked via SHA-256 manifest (`15` verified files).
- Deterministic engine-disjoint holdout (`80/20`) and 5-fold `GroupKFold` manifests saved in `data/processed/splits/`.
- 9/9 automated unit tests passing (`pytest`).

**Next (Stage 1, awaiting review/go-ahead):** Implement causal past-only feature engineering + regime-conditioned normalization (fit on train only) and train/compare `Linear Regression`, `Ridge`, `Random Forest`, `XGBoost`, and `LightGBM` across capped (`125`) vs. uncapped RUL with `SHAP` explainability.
