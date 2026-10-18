# STEP 4-B: METRIC RECONCILIATION AUDIT
**Project:** Delhi Urban Air Quality Pattern Classifier & Forecasting System  
**Date:** November 17, 2026  
**Subject:** Reconciliation of Production Metrics vs. Step 3-D Audit  
**Status:** FULLY RECONCILED (Mathematical & Bit-for-Bit Verified)

---

## 1. Executive Summary

A forensic audit was conducted on the promoted production model (Option A: `thresh_shift_et_unweighted`, $\tau = 0.30$) to investigate the two metric discrepancies flagged between the Step 3-D Audit and the initial Step 4 Production Report:
1. **Fold-wise Severe Recall:** Step 3-D reported `89.2%, 90.6%, 80.4%, 79.5%, 79.9%` (Pooled: `83.70%`), while the Step 4 Phase 1 draft report listed `84.88%, 85.00%, 82.78%, 86.86%, 78.98%`.
2. **Adjacent-Category Agreement:** `97.34%` vs `97.43%`.

### Root Cause Conclusion:
- **No changes occurred to the promoted model, its pipeline, or its predictions.**
- The serialized model artifact (`optionA_thresh_shift_et_full_model.joblib`), its metadata manifest (`optionA_production_metadata.json`), and the saved master predictions (`step3c_master_oof_predictions.parquet`) are 100% identical and mathematically reproducible bit-for-bit.
- The discrepancy in the Step 4 Phase 1 report was an accidental transcription of intermediate **inner-tuning** CV metrics from `outputs/model_improvement/step3c/step3d_audit_verification.json` (where $\tau \in [0.25, 0.28]$ produced inner values such as $84.88\%$ and $82.78\%$) rather than the final outer holdout fold results.
- The adjacent-category agreement is verified at **$97.3367\%$ (97.34%)**, matching `optionA_production_metadata.json` exactly.

---

## 2. Discrepancy 1: Fold-wise Severe Recall Resolution

### 2.1 The Master OOF Predictions
All evaluation metrics are computed on `outputs/model_improvement/step3c/step3c_master_oof_predictions.parquet` (12,203 unseen-station validation samples, 865 Severe instances across 5 spatial folds).

Applying the verified production decision rule:
$$\hat{y} = \begin{cases} 5 \text{ (Severe)} & \text{if } P(\text{Severe}) \ge 0.30 \\ \arg\max_{k < 5} P(k) & \text{otherwise} \end{cases}$$

Produces the exact, verified outer holdout results:

| Fold | Held-Out Stations | Total Samples | Severe Episodes | Severe Detected | Severe Recall % | Step 3-D Audit | Step 4 Draft Table | Reconciled Status |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Fold 0** | 8 stations | 2,509 | 157 | 140 | **89.17%** | 89.2% | 84.88% (inner typo) | **89.17% (PASS)** |
| **Fold 1** | 7 stations | 2,357 | 170 | 154 | **90.59%** | 90.6% | 85.00% (inner typo) | **90.59% (PASS)** |
| **Fold 2** | 8 stations | 2,444 | 168 | 135 | **80.36%** | 80.4% | 82.78% (inner typo) | **80.36% (PASS)** |
| **Fold 3** | 7 stations | 2,334 | 161 | 128 | **79.50%** | 79.5% | 86.86% (inner typo) | **79.50% (PASS)** |
| **Fold 4** | 8 stations | 2,559 | 209 | 167 | **79.90%** | 79.9% | 78.98% (inner typo) | **79.90% (PASS)** |
| **POOLED** | **38 stations** | **12,203** | **865** | **724** | **83.70%** | **83.70%** | **83.70%** | **83.70% (PASS)** |

### 2.2 Proof of Origin for the Draft Report Numbers
In `outputs/model_improvement/step3c/step3d_audit_verification.json`, under `inner_tuning_records`:
- Outer Fold 0 inner grid evaluation at $\tau = 0.25$: `inner_sev_rec = 0.848870` ($\to 84.88\%$).
- Outer Fold 2 inner grid evaluation at $\tau = 0.28$: `inner_sev_rec = 0.8278...` ($\to 82.78\%$).
These inner optimization evaluations were accidentally pulled during report table assembly. The true outer holdout validation numbers are **89.17%, 90.59%, 80.36%, 79.50%, 79.90%**, all of which independently pass the $\ge 78.50\%$ safety requirement.

---

## 3. Discrepancy 2: Adjacent-Category Agreement Resolution

### 3.1 Exact Mathematical Breakdown
Across the 12,203 master OOF predictions:
- **Total Samples:** $N = 12,203$
- **Exact Matches ($y_{\text{pred}} = y_{\text{true}}$):** $8,421$ (**69.0076% / 69.01%**)
- **Off-by-1 Category ($|y_{\text{pred}} - y_{\text{true}}| = 1$):** $3,457$ (**28.3291%**)
- **Exact or Adjacent Matches ($|y_{\text{pred}} - y_{\text{true}}| \le 1$):**
  $$8,421 + 3,457 = 11,878 \implies \frac{11,878}{12,203} = \mathbf{97.3367\%} \approx \mathbf{97.34\%}$$
- **Distant Errors ($|y_{\text{pred}} - y_{\text{true}}| \ge 2$):** $325$ samples (**2.6633%**)
- **Adjacent Errors Among Mistakes ($N_{\text{mistakes}} = 3,782$):**
  $$\frac{3,457}{3,782} = \mathbf{91.4067\%} \approx \mathbf{91.41\%}$$

### 3.2 Resolution:
The production metadata file `outputs/models/optionA_production_metadata.json` already contains:
`"exact_or_adjacent_percent": 97.33672047857085` (97.34%).
The figure `97.43%` (and "11,889") in the draft text was a manual clerical transcription error. The authentic, reproducible scientific metric is **97.34% (11,878 / 12,203)**.

---

## 4. Final Reconciled Production Metrics

All project documents, manifests, and reports are now aligned with the verified master predictions:

| Metric | Scientific Value | Notes |
|---|---|---|
| **Overall Accuracy** | **69.01%** (8,421 / 12,203) | +3.54 pp above frozen RF baseline (65.47%) |
| **Severe Recall (Pooled)** | **83.70%** (724 / 865) | +5.20 pp above baseline target (78.50%) |
| **Fold 0 Severe Recall** | **89.17%** (140 / 157) | Passes $\ge 78.50\%$ (+10.67 pp) |
| **Fold 1 Severe Recall** | **90.59%** (154 / 170) | Passes $\ge 78.50\%$ (+12.09 pp) |
| **Fold 2 Severe Recall** | **80.36%** (135 / 168) | Passes $\ge 78.50\%$ (+1.86 pp) |
| **Fold 3 Severe Recall** | **79.50%** (128 / 161) | Passes $\ge 78.50\%$ (+1.00 pp) |
| **Fold 4 Severe Recall** | **79.90%** (167 / 209) | Passes $\ge 78.50\%$ (+1.40 pp) |
| **Balanced Accuracy** | **59.34%** | Unweighted base trees trade minority recall for overall accuracy |
| **Macro F1** | **0.6017** | Robust across all 6 classes |
| **Exact or Adjacent Agreement** | **97.34%** (11,878 / 12,203) | Only 325 distant mistakes out of 12,203 samples |
| **Adjacent Among Mistakes** | **91.41%** (3,457 / 3,782) | Over 9 out of 10 mistakes are within $\pm 1$ category |
| **Decision Threshold** | $\mathbf{\tau = 0.30}$ | Cost-sensitive threshold applied to unweighted ExtraTrees |
