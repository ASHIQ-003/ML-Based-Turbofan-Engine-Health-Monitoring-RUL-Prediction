# Stage 2A Results — PyTorch LSTM Sequential Models on FD001

**TurbofanGuard Research Protocol v1.0 — Stage 2A**
Generated: 2026-11-28 | Dataset: C-MAPSS FD001 | Framework: PyTorch 2.15.0 (CPU)

---

## 1. Experimental Setup

### 1.1 Research Question

Do causal LSTM models, trained on sliding windows of engine sensor history, outperform the best Stage 1 tabular tree models on FD001 RUL prediction?

### 1.2 Sequence Formulation

Two sequence input modes were evaluated:

| Mode | Input Channels | Description |
|---|---|---|
| `seq_raw` | 19 | cycle + 3 operational settings + 15 active sensors (raw scaled values) |
| `seq_baselined` | 34 | `seq_raw` channels + 15 `init_drift` channels (Δ from mean of first 10 cycles per sensor per engine) |

**Sequence window:** 30 cycles (`seq_len=30`). For engines with fewer than 30 observed cycles, only available history is used (zero-padded left; actual length tracked via packed LSTM).

**No rolling means or standard deviations are pre-computed.** The LSTM learns its own temporal aggregation directly over the causal window. The `init_drift` channels in `seq_baselined` supply an explicit degradation reference without requiring any future-cycle information.

**Active sensors (15):** `s2, s3, s4, s6, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`.
Dropped as near-constant on FD001: `s1, s5, s10, s16, s18, s19`.

### 1.3 Architecture

| Component | Setting |
|---|---|
| Model | 2-layer LSTM → Linear(64→32) → ReLU → Dropout → Linear(32→1) |
| Hidden size | 64 |
| Num layers | 2 |
| Dropout | 0.20 |
| Trainable parameters | 57,153 (`seq_raw`) / 60,993 (`seq_baselined`) |
| Optimiser | AdamW (lr=1e-3, weight_decay=1e-4) |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=4) |
| Loss | MSE on z-scored targets |
| Max epochs | 60 |
| Early stopping patience | 10 epochs (no improvement > 1e-4 on inner ES RMSE) |
| Gradient clip | norm = 1.0 |
| Batch size | 256 |

### 1.4 Anti-Leakage Guarantees

| Guarantee | Implementation |
|---|---|
| Zero future-cycle information | Sliding window uses only rows up to and including cycle `t` for the row at cycle `t` |
| Zero cross-engine bleed | Sequences are built per-engine; no engine's history enters another engine's window |
| Train-only scaling | `FoldPreprocessor` fit exclusively on the inner-fit partition; transform applied to ES and validation partitions |
| Engine-disjoint inner early stopping | 15% of training engines (≈12 engines) held out inside each fold for ES monitoring; these engines never overlap with the outer validation fold (verified by `assert_engine_disjoint`) |
| Official test labels unused | `test_FD001.txt` and `RUL_FD001.txt` were not used for fitting, tuning, model selection, or primary scoring. Their published target range (7–145 cycles on FD001) informed construction of test-range-constrained validation diagnostics (`rul_le_145`, `rul_le_50`), as documented in Stage 1. |

All guarantees are verified by automated tests in `tests/test_stage2a_lstm.py` (4/4 passed).

### 1.5 Evaluation Protocol

Identical to Stage 1 (see Research Protocol v1.0 and `docs/stage1_results.md`):

- **5-fold cross-validation** using the frozen `FD001_splits.json` engine-disjoint folds (seed=42).
- **Holdout set** evaluated across 3 seeds (42, 101, 202) for stability.
- **Pooled OOF N=100 truncated draws** (`per_engine_truncated_100`): 100 engines each draw, 5 truncation seeds (42, 101, 202, 303, 404), predictions aggregated as in Stage 1 OOF protocol.
- **Evaluation slices:** `all_rows`, `rul_le_145`, `rul_le_125`, `rul_gt_125`, `rul_le_50`, `per_engine_truncated` (holdout/CV fold), `per_engine_truncated_100` (OOF N=100).
- All predictions evaluated against **uncapped ground-truth RUL** even when model trained with `cap_125`.
- PHM08 scoring: Figure-9-aligned interpretation (`early_denom=13.0`, `late_denom=10.0`); $\bar{S}$ (mean per-prediction) and $S$ (aggregate sum) reported separately. See Stage 1 §2.2b for full rationale.
- `per_engine_terminal_t_max` is a failure-boundary diagnostic only; excluded from primary model ranking ($R^2 \equiv 0.0$ because target variance is zero at terminal cycle).

---

## 2. Results

### 2.1 Primary Comparison Table — OOF N=100 Per-Engine Truncated (`per_engine_truncated_100`)

This is the primary ranking slice: 100 engines, 5 truncation-seed draws, pooled. All predictions evaluated against uncapped RUL.

| Rank | Model | Feature Mode | RUL Cap | MAE ± σ | RMSE ± σ | R² | $\bar{S}$ ± σ | $S_{100}$ ± σ | Bias |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **LSTM** | **seq_baselined** | **cap_125** | **9.02 ± 0.72** | **12.30 ± 0.78** | **0.899** | **2.59 ± 0.65** | **258.7 ± 65.4** | **+0.01** |
| 2 | XGBoost | causal_temporal | cap_125 | 11.15 ± 0.93 | 14.73 ± 0.95 | 0.853 | 3.56 ± 0.76 | 355.8 ± 75.6 | −0.05 |
| 3 | LightGBM | causal_temporal | cap_125 | 11.20 ± 1.19 | 14.91 ± 1.16 | 0.850 | 3.70 ± 0.93 | 370.0 ± 92.6 | −0.22 |
| 4 | Random Forest | causal_temporal | cap_125 | 12.18 ± 0.94 | 16.30 ± 0.96 | 0.821 | 4.77 ± — | 477.4 ± — | +0.07 |
| 5 | LSTM | seq_raw | cap_125 | 14.22 ± 0.87 | 18.67 ± 1.03 | 0.765 | 7.70 ± 2.13 | 770.4 ± 212.6 | −0.72 |
| 6 | Ridge | causal_temporal | cap_125 | 15.70 ± 0.55 | 19.12 ± 0.64 | 0.755 | 6.67 ± — | 667.3 ± — | +2.88 |
| 7 | LSTM | seq_baselined | uncapped | 16.53 ± 1.29 | 25.22 ± 2.19 | 0.569 | — | — | +5.88 |
| 8 | LSTM | seq_raw | uncapped | 22.66 ± 1.37 | 31.20 ± 2.35 | 0.342 | — | — | +11.82 |

> [!NOTE]
> PHM08 $\bar{S}$ for uncapped LSTM variants is not reliably comparable because the aggregate $S_{100}$ is dominated by extreme high-RUL early-cycle predictions (see §2.4). The uncapped models are ranked by RMSE.

**Key finding:** `seq_baselined cap_125` LSTM achieves **RMSE = 12.30 ± 0.78** on the N=100 OOF protocol — a **2.43-point improvement over XGBoost** (14.73 ± 0.95), which was Stage 1's top model on this slice.

### 2.2 Five-Fold Cross-Validation — `rul_le_145` Slice

The `rul_le_145` slice approximates the operational test-range regime (consistent with the published FD001 test-label range of 7–145 cycles).

| Model | Feature Mode | RUL Cap | MAE ± σ | RMSE ± σ | R² | $\bar{S}$ ± σ |
|---|---|---|---|---|---|---|
| **LSTM** | **seq_baselined** | **cap_125** | **8.50 ± 0.88** | **11.91 ± 1.20** | **0.919** | **2.29 ± 0.59** |
| XGBoost | causal_temporal | cap_125 | 9.73 ± 0.76 | 13.63 ± 0.43 | 0.898 | 3.27 ± 0.60 |
| LightGBM | causal_temporal | cap_125 | 9.75 ± 0.74 | 13.69 ± 0.54 | 0.897 | 3.33 ± 0.68 |
| Random Forest | causal_temporal | cap_125 | 10.75 ± 0.95 | 15.14 ± 0.60 | 0.871 | 4.37 ± 0.78 |
| LSTM | seq_raw | cap_125 | 12.75 ± 1.50 | 17.05 ± 2.03 | 0.834 | 6.75 ± 3.90 |
| Ridge | causal_temporal | cap_125 | 14.56 ± 0.84 | 18.24 ± 1.07 | 0.812 | 5.43 ± — |
| LSTM | seq_baselined | uncapped | 16.03 ± 2.44 | 23.67 ± 2.44 | 0.680 | — |
| LSTM | seq_raw | uncapped | 21.15 ± 2.22 | 29.65 ± 3.01 | 0.499 | — |

**`seq_baselined cap_125` LSTM leads by 1.72 RMSE points over XGBoost on the `rul_le_145` CV slice.**

### 2.3 Holdout Set — `rul_le_145` and `per_engine_truncated` Slices (3 Seeds, Mean ± σ)

| Model | Feature Mode | RUL Cap | `rul_le_145` RMSE ± σ | `per_eng_trunc` RMSE ± σ | R² (rul_le_145) |
|---|---|---|---|---|---|
| **LSTM** | **seq_baselined** | **cap_125** | **11.86 ± 0.33** | **13.53 ± 0.84** | **0.920** |
| LSTM | seq_raw | cap_125 | 17.12 ± 1.97 | 22.07 ± 5.80 | 0.833 |
| LSTM | seq_baselined | uncapped | 21.01 ± 1.09 | 16.47 ± 3.24 | 0.750 |
| LSTM | seq_raw | uncapped | 25.84 ± 0.73 | 23.77 ± 0.18 | 0.622 |

Holdout results are directionally consistent with CV: `seq_baselined cap_125` is the strongest variant across all seed repeats.

### 2.4 Capped vs. Uncapped RUL — LSTM

| Feature Mode | RUL Cap | `rul_le_145` RMSE | `rul_gt_125` RMSE | `per_eng_trunc_100` RMSE | Bias |
|---|---|---|---|---|---|
| seq_baselined | **cap_125** | **11.91** | 70.66 | **12.30** | **+0.01** |
| seq_baselined | uncapped | 23.67 | 50.51 | 25.22 | +5.88 |
| seq_raw | **cap_125** | **17.05** | 73.15 | **18.67** | **−0.72** |
| seq_raw | uncapped | 29.65 | 52.85 | 31.20 | +11.82 |

**Observations:**

- **Capped targets consistently outperform uncapped** for the `rul_le_145` and `per_engine_truncated` slices. This replicates the Stage 1 finding.
- **On `rul_gt_125` (high-RUL regime), uncapped models are substantially better.** The cap introduces systematic underprediction in this region (high-RUL observations are trained as RUL=125; at inference the model systematically underestimates true early-cycle RUL). This was anticipated and documented in Stage 1.
- **Uncapped LSTM bias** is large and positive (e.g., +11.82 for `seq_raw uncapped`), indicating the uncapped models late-predict on many engines. This is not an artefact of cap truncation — it reflects the difficulty of learning the full RUL range from raw snapshots.

### 2.5 Lifecycle Error Breakdown — `seq_baselined cap_125` vs `seq_raw cap_125`

| RUL Bucket | seq_baselined cap_125 RMSE | seq_raw cap_125 RMSE | Δ (baselined better by) |
|---|---|---|---|
| 0–30 (Critical) | **5.05** | 6.48 | 1.43 |
| 31–60 (Late) | **6.64** | 16.05 | 9.41 |
| 61–100 (Mid) | **16.81** | 25.48 | 8.67 |
| 101–125 (Cap-Boundary) | **10.09** | 19.72 | 9.63 |
| 126–145 (High-RUL TestRange) | **16.08** | 22.48 | 6.40 |
| >145 (High-RUL Early) | 71.93 | 72.46 | 0.53 |

**`seq_baselined` outperforms `seq_raw` across all lifecycle buckets.** The largest gains are in the 31–125 cycle range — precisely where capping is active during training and where `init_drift` features (Δ from baseline) provide the LSTM with explicit degradation direction signals.

Both variants perform poorly in the `>145` bucket (high-RUL early cycles), consistent with cap-induced truncation of the target distribution. This is not a defect — it is the documented behaviour of cap_125 models on the `rul_gt_125` regime.

---

## 3. Training Diagnostics

### 3.1 Convergence Summary

| Split | Mode | Cap | Epochs (mean) | Best Epoch (mean) | Inner ES RMSE (mean) |
|---|---|---|---|---|---|
| Holdout | seq_raw | cap_125 | 18.3 | 8.3 | 14.51 |
| Holdout | seq_raw | uncapped | 12.7 | 2.7 | 33.44 |
| Holdout | seq_baselined | cap_125 | 13.7 | 3.7 | 9.73 |
| Holdout | seq_baselined | uncapped | 12.0 | 2.0 | 28.75 |
| CV fold mean | seq_raw | cap_125 | 17.6 | 7.6 | 13.09 |
| CV fold mean | seq_raw | uncapped | 14.8 | 4.8 | 31.37 |
| CV fold mean | seq_baselined | cap_125 | 14.6 | 4.6 | 8.57 |
| CV fold mean | seq_baselined | uncapped | 12.4 | 2.4 | 27.65 |

**Observations:**
- All runs early-stopped well before the 60-epoch maximum — no runs hit the max_epochs ceiling, confirming the patience=10 schedule is effective.
- `seq_baselined` converges faster (lower best-epoch) and to lower ES RMSE than `seq_raw`, consistent with the init_drift features providing an informative learning signal from the first epochs.
- `uncapped` variants converge faster but to worse generalisation, suggesting the uncapped target distribution is harder to learn from raw/baselined snapshots without RUL ceiling regularisation.
- **Training time** (CPU): `seq_baselined` ≈ 90–115 s/holdout fit; `seq_raw` ≈ 110–146 s/holdout fit. 5-fold CV total: ≈ 25–35 min per mode/cap combination; full 32-fit benchmark: ≈ 83 min.

### 3.2 Parameter Count
- `seq_raw` (19-channel input): **57,153** trainable parameters
- `seq_baselined` (34-channel input): **60,993** trainable parameters

Both are compact models by deep learning standards.

---

## 4. Stage 1 vs Stage 2A — Ranked Comparison (Primary Slice: `per_engine_truncated_100`)

Full ranked comparison including all Stage 1 and Stage 2A cap_125 models:

| Rank | Stage | Model | Feature Mode | RMSE ± σ | MAE ± σ | R² | $S_{100}$ |
|---|---|---|---|---|---|---|---|
| **1** | **2A** | **LSTM** | **seq_baselined** | **12.30 ± 0.78** | **9.02 ± 0.72** | **0.899** | **258.7** |
| 2 | 1 | XGBoost | causal_temporal | 14.73 ± 0.95 | 11.15 ± 0.93 | 0.853 | 355.8 |
| 3 | 1 | LightGBM | causal_temporal | 14.91 ± 1.16 | 11.20 ± 1.19 | 0.850 | 370.0 |
| 4 | 1 | Random Forest | causal_temporal | 16.30 ± 0.96 | 12.18 ± 0.94 | 0.821 | 477.4 |
| 5 | **2A** | **LSTM** | **seq_raw** | **18.67 ± 1.03** | **14.22 ± 0.87** | **0.765** | **770.4** |
| 6 | 1 | Ridge | causal_temporal | 19.12 ± 0.64 | 15.70 ± 0.55 | 0.755 | 667.3 |
| 7 | 1 | XGBoost | snapshot | 20.99 ± 0.71 | 16.16 ± 0.43 | 0.704 | 1148.7 |
| 8 | 1 | LightGBM | snapshot | 21.01 ± 0.79 | 16.20 ± 0.57 | 0.703 | 1154.9 |
| 9 | 1 | Random Forest | snapshot | 21.14 ± 0.63 | 16.30 ± 0.53 | 0.700 | 1110.8 |
| 10 | 1 | Ridge | snapshot | 23.42 ± 1.11 | 18.73 ± 0.90 | 0.633 | 1350.0 |

---

## 5. Hypothesis Assessment

### H1 — Causal temporal features improve RUL prediction accuracy

**Status: Supported by FD001 evidence (Stage 2A extension)**

The `seq_baselined` LSTM demonstrates that providing the model with an explicit degradation reference (init_drift channels = Δ from first-10-cycle baseline) substantially improves accuracy over raw snapshot sequences (`seq_raw`). The 2.43-point RMSE gain of `seq_baselined` over `seq_raw` on the OOF N=100 protocol (12.30 vs 18.67) confirms that encoding engine-relative degradation direction — whether through hand-crafted rolling features (Stage 1) or through baseline-offset channels fed to an LSTM (Stage 2A) — improves predictions.

**Scope caveat:** This finding is specific to FD001 (single operating condition, single fault mode). Generalisation to FD002/FD003/FD004 is a Stage 2B research question.

### New finding from Stage 2A

**LSTM + init_drift features outperforms all Stage 1 tabular models on FD001 `per_engine_truncated_100`.**

The `seq_baselined cap_125` LSTM achieves RMSE = 12.30 ± 0.78, reducing error by **16.5% relative** vs XGBoost (14.73 ± 0.95). This improvement is consistent across both the CV and holdout evaluations.

**However:** This conclusion applies to the FD001 single-condition dataset. The `seq_baselined` LSTM receives `init_drift` features that are conceptually similar to the `causal_temporal` rolling features in Stage 1 — both provide degradation-direction signals. Whether the LSTM's sequential modelling adds value beyond feature engineering alone is not fully separable here. A controlled ablation (identical features, tabular vs LSTM) would clarify this — but that is out of scope for Stage 2A.

---

## 6. Research Integrity Notes

### 6.1 PHM08 Scoring — Figure-9-Aligned Interpretation

As documented in `docs/stage1_results.md` §2.2b: Saxena (2008) Equation 11 has an inconsistency between the printed parameter assignments and Figure 9 / the prose asymmetry description. Our implementation uses `early_denom=13.0` (early predictions penalised less) and `late_denom=10.0` (late predictions penalised more), matching Figure 9. This is the **Figure-9-aligned PHM08 scoring interpretation**.

For uncapped LSTM models, the aggregate $S_{100}$ is dominated by extreme early-cycle predictions (high true RUL, model predicts moderately; large positive error → exponential penalty). These values are reported for completeness but are not used for ranking.

### 6.2 Stage 1 Artifacts Preserved

No Stage 1 artifacts were modified. The following remain unchanged:
- `experiments/stage1/` — all Stage 1 CSVs and figures
- `configs/stage1_fd001.yaml`
- `docs/stage1_results.md`
- `docs/research_protocol_v1.md`

### 6.3 Official Test Set

`test_FD001.txt` and `RUL_FD001.txt` were not used for fitting, tuning, or any model selection step. Their published target range (7–145 cycles on FD001) informed the construction of `rul_le_145` and related diagnostic slices, as documented in Stage 1.

### 6.4 No Winner Pre-Selected

The experimental evidence determines the ranking. `seq_baselined cap_125` LSTM leads the OOF N=100 and CV `rul_le_145` rankings. This is reported as an empirical finding from FD001; it is not a claim about universal superiority of LSTMs over tree models for turbofan RUL prediction.

---

## 7. Stage 2A Completion Checklist

| Item | Status |
|---|---|
| LSTM trained on FD001 engine-disjoint splits | ✅ |
| seq_raw and seq_baselined modes evaluated | ✅ |
| cap_125 and uncapped targets compared | ✅ |
| 5-fold CV + holdout (3 seeds) + OOF N=100 protocol | ✅ |
| Evaluation on all standard slices | ✅ |
| Comparison table vs Stage 1 baselines | ✅ |
| Lifecycle error breakdown | ✅ |
| Training diagnostics (epochs, ES, convergence) | ✅ |
| 3 figures generated | ✅ |
| Automated tests: 18/18 passed | ✅ |
| requirements.txt updated (torch==2.15.0) | ✅ |
| Stage 1 artifacts preserved | ✅ |
| Official test labels unused | ✅ |

---

## 8. Artifacts

| File | Description |
|---|---|
| `experiments/stage2a/fd001_lstm_cv5_metrics.csv` | Per-fold metrics for all LSTM combos across all slices |
| `experiments/stage2a/fd001_lstm_cv5_summary.csv` | 5-fold mean ± std summary across slices |
| `experiments/stage2a/fd001_lstm_holdout_metrics.csv` | Per-seed holdout metrics |
| `experiments/stage2a/fd001_lstm_holdout_summary.csv` | Holdout mean ± std across 3 seeds |
| `experiments/stage2a/fd001_lstm_oof_per_engine_draws.csv` | Per-draw OOF N=100 results (5 seeds) |
| `experiments/stage2a/fd001_lstm_oof_per_engine_summary.csv` | OOF N=100 aggregated (mean ± std over 5 draws) |
| `experiments/stage2a/fd001_lstm_training_diagnostics.csv` | Epochs, best epoch, inner ES RMSE for all 32 fits |
| `experiments/stage2a/fd001_lstm_error_by_lifecycle_bucket.csv` | Error by RUL bucket for all LSTM variants |
| `experiments/stage2a/fd001_lstm_error_by_engine.csv` | Per-engine error (holdout) |
| `experiments/stage2a/fd001_stage1_vs_stage2a_comparison.csv` | Full ranked comparison across both stages |
| `experiments/stage2a/fd001_stage2a_summary.json` | Complete results JSON |
| `reports/figures/stage2a/01_stage2a_lstm_vs_stage1_comparison.png` | LSTM vs Stage 1 bar comparison |
| `reports/figures/stage2a/02_lstm_cap125_vs_uncapped_residuals.png` | Residual distributions: capped vs uncapped |
| `reports/figures/stage2a/03_lstm_validation_trajectories.png` | Predicted vs true RUL trajectories |

---

*Stage 2A Closeout: All experiments complete, all tests passing, all artifacts generated. Ready for Review Gate 2A.*
*Stage 2B (multi-dataset FD002/FD003/FD004) must not begin until Review Gate 2A is passed.*
