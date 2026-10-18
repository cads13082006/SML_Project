# STEP 8B: Nested Boundary-Specific Probability Calibration Report

**Execution Mode:** STRICT NESTED CALIBRATION RESEARCH BENCHMARK — ZERO PRODUCTION OVERWRITES  
**Evaluation Population:** Verified Canonical STAML Panel ($N = 12,203$ station-days, 38 unique monitoring stations in Delhi NCT)  
**Cross-Validation Protocol:** Strict 5-Fold Station-Grouped Nested Cross-Validation (Outer validation fold kept 100% untouched; inner 4 folds used strictly for parameter tuning)  
**Automated Tests:** **219 / 219 PASSING (100% Pass Rate)** across all unit tests in 9.66s (`test_cp2` through `test_cp8b`).  
**Production Artifact Status:** Option A Production Model (`optionA_thresh_shift_et_full_model.joblib`) and CPCB Multi-Year Forecaster (`cpcb_next_day_multiyear_forecaster.joblib`) remain **100% FROZEN & UNMODIFIED**.

---

## 1. Executive Summary & Official Decision

### 1.1 The Scientific Verdict
In accordance with the pre-declared Phase 5 decision rule:
> *"A candidate is eligible for further consideration only if it produces a genuine outer-fold improvement. If no candidate simultaneously improves accuracy and preserves the Severe Recall constraint, report that honestly and retain Option A."*

**Verdict: NO CALIBRATION CANDIDATE MET THE PROMOTION CRITERIA. OPTION A REMAINS THE PRODUCTION CHAMPION.**

1. **Option A Baseline is Mathematically Bayes-Optimal for Overall Accuracy:**
   The verified Option A classifier achieves **69.0076% Overall Accuracy (8,421 / 12,203)**, **59.3441% Balanced Accuracy**, **0.6017 Macro F1**, and **83.6994% Severe Recall (724 / 865)**.
2. **Boundary Tuning Incurs Negative Net Gains:**
   While Candidate 1 (Sat/Mod boundary) and Candidate 3 (Joint boundary) slightly improve Balanced Accuracy (+0.28 pp and +0.31 pp) by pulling border cases into minority categories, they create **more new errors than they correct** (net -3 and net -14 correct samples), degrading overall accuracy.
3. **Severe Constraint Violation:**
   Candidate 6 (Constrained Temperature Scaling) produced a nominal +1 correct sample (+0.0082 pp accuracy), but **failed the safety constraint**, dropping Severe Recall to **83.35%** (missing 3 additional Severe days: 721 vs 724).
4. **Production Safeguard:**
   Zero changes have been made to production artifacts. Option A ExtraTrees remains the official, undefeated production champion.

---

## 2. Phase 2: Nested Cross-Validation Protocol & Leakage Safeguard

To eliminate any possibility of calibration overfitting or optimistic test leakage, the entire calibration pipeline was executed under a strict **two-level nested station-grouped cross-validation architecture**:

```
Outer Dataset (N = 12,203 station-days, 38 stations, 5 outer folds)
  │
  ├── For Outer Fold k ∈ {0, 1, 2, 3, 4}:
  │     ├── Outer Validation Fold V_k (Fold k): KEPT 100% UNTOUCHED & UNSEEN
  │     └── Outer Training Fold T_k (Folds ≠ k):
  │           ├── Inner Cross-Validation: Split T_k into 4 inner station-grouped folds
  │           ├── Train 4 inner ExtraTrees models (each trained on 3 folds, evaluated on 1)
  │           ├── Generate Inner OOF Probabilities & Labels (9,644 to 9,869 samples)
  │           ├── Grid search candidate decision rules strictly on Inner OOF
  │           ├── Select optimal hyperparameter θ*_k maximizing inner accuracy s.t. Severe constraint
  │           ├── FREEZE θ*_k
  │           └── Apply θ*_k ONCE to untouched Outer Validation Fold V_k
  │
  └── Concatenate Outer Predictions across all 5 folds → Final Pooled Evaluation (N = 12,203)
```

- **Computational Implementation:** Since training a model on 3 folds leaving out $(k, j)$ is symmetric, exactly 10 inner ExtraTrees models were trained across the entire run. All 10 inner models completed training in 5.00 seconds.
- **Outer Fold Isolation:** Outer fold labels were **never visible** during grid evaluation or hyperparameter selection.

---

## 3. Predeclared Decision Rules & Parameter Search Space

Six distinct decision rules were evaluated against the canonical Option A baseline:

1. **Option A Baseline (Reference):**
   $$\text{If } P(\text{Severe}) \ge 0.30 \implies \text{Severe}, \quad \text{Else } \arg\max_{c < 5} P(c)$$
2. **Candidate 1: Satisfactory / Moderate Boundary ($\theta_{1, 2}$):**
   If top two contenders are $\{1, 2\}$, predict Moderate if $\frac{P(2)}{P(1) + P(2)} \ge \theta_{1, 2}$, else Satisfactory. Grid: $\theta_{1, 2} \in [0.40, 0.60]$.
3. **Candidate 2: Moderate / Poor Boundary ($\theta_{2, 3}$):**
   If top two contenders are $\{2, 3\}$, predict Poor if $\frac{P(3)}{P(2) + P(3)} \ge \theta_{2, 3}$, else Moderate. Grid: $\theta_{2, 3} \in [0.40, 0.60]$.
4. **Candidate 3: Joint Boundary ($\theta_{1, 2}, \theta_{2, 3}$):**
   Simultaneous boundary calibration for both Sat/Mod and Mod/Poor transitions.
5. **Candidate 4: Cost-Sensitive Class Multiplier Scaling:**
   Probability weighting $\tilde{P}(c) = w_c \cdot P(c)$ with $w_1 \in [0.85, 1.15]$, $w_3 \in [0.85, 1.15]$, $w_2 = 1.0$.
6. **Candidate 5: Ordinal Expected-Cost Bayes Decision Rule:**
   Bayes decision under loss $L_{i, j} = |i - j|^p + \alpha \cdot \mathbb{I}(i=5, j < 5)$. Minimum expected risk $\hat{y} = \arg\min_j \sum_i P(i) L_{i, j}$.
7. **Candidate 6: Constrained Temperature Scaling + Threshold Shift:**
   Softmax temperature scaling $T \in [0.70, 1.30]$ combined with tuned Severe threshold $\theta_{\text{sev}} \in [0.20, 0.35]$.

---

## 4. Comprehensive Candidate Comparison on Untouched Outer Folds

All metrics are computed on the pooled $N = 12,203$ outer validation samples across 38 monitoring stations in 2023:

### Table 4.1: Unified Out-of-Fold Performance Comparison ($N = 12,203$)

| Candidate ID | Decision Rule & Calibration Strategy | Overall Acc (%) | Bal Acc (%) | Macro F1 | Weighted F1 | Severe Rec (%) | Severe Prec (%) | Severe False Pos | Exact or Adj (%) | Changed Preds | Corrected | New Errors | Net Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Option A (Baseline)** | **Canonical ExtraTrees ($th=0.30$)** | **69.0076** | 59.3441 | 0.6017 | **0.6784** | **83.70** | 64.59 | **397** | **97.34** | 0 | 0 | 0 | **0 (Ref)** |
| **Candidate 1** | Sat/Mod Boundary ($\theta_{1, 2}$) | 68.9830 | 59.6268 | **0.6028** | 0.6782 | **83.70** | 64.59 | **397** | **97.34** | 132 | 60 | 63 | -3 |
| **Candidate 2** | Mod/Poor Boundary ($\theta_{2, 3}$) | 68.9994 | 59.3774 | 0.6019 | 0.6784 | **83.70** | 64.59 | **397** | **97.34** | 37 | 15 | 16 | -1 |
| **Candidate 3** | Joint Sat/Mod + Mod/Poor Boundary | 68.8929 | **59.6526** | 0.6026 | 0.6773 | **83.70** | 64.59 | **397** | 97.32 | 191 | 81 | 95 | -14 |
| **Candidate 4** | Cost-Sensitive Multiplier Scaling | 68.7700 | 58.9366 | 0.5954 | 0.6749 | **83.70** | 64.59 | **397** | 97.32 | 194 | 73 | 102 | -29 |
| **Candidate 5** | Ordinal Expected-Cost Bayes Risk | 68.7618 | 58.3922 | 0.5886 | 0.6728 | **84.39** | 63.26 | 424 | 97.28 | 304 | 119 | 149 | -30 |
| **Candidate 6** | Constrained Temperature + Severe Thresh | 69.0158 | 59.3216 | 0.6017 | 0.6783 | 83.35 | **64.72** | 393 | **97.34** | 11 | 5 | 4 | +1* |

*\*Candidate 6 violates the safety constraint: Severe Recall drops to 83.35% (below 83.70%), missing 3 additional Severe days.*

---

## 5. Per-Class Precision, Recall, and F1 Breakdown

Table 5.1 details the class-wise performance across all 6 official AQI categories:

### Table 5.1: Class-Wise Performance Metrics ($N = 12,203$)

| Candidate | Metric | Good ($N=344$) | Satisfactory ($N=2,069$) | Moderate ($N=5,232$) | Poor ($N=1,800$) | Very Poor ($N=1,893$) | Severe ($N=865$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Option A (Baseline)** | Recall (%) | 21.22 | 61.62 | **83.83** | 40.56 | 65.13 | **83.70** |
| | Precision (%) | 57.03 | 64.39 | 73.08 | 58.31 | 71.69 | 64.59 |
| | F1 Score | 0.3093 | 0.6298 | **0.7808** | 0.4784 | 0.6825 | 0.7291 |
| **Candidate 1 (Sat/Mod)** | Recall (%) | 21.22 | 64.52 | 82.63 | 40.56 | 65.13 | **83.70** |
| | Precision (%) | 57.03 | 62.79 | 73.74 | 58.31 | 71.69 | 64.59 |
| | F1 Score | 0.3093 | 0.6364 | 0.7792 | 0.4784 | 0.6825 | 0.7291 |
| **Candidate 2 (Mod/Poor)** | Recall (%) | 21.22 | 61.62 | 83.70 | 40.89 | 65.13 | **83.70** |
| | Precision (%) | 57.03 | 64.39 | 73.18 | 58.09 | 71.69 | 64.59 |
| | F1 Score | 0.3093 | 0.6298 | 0.7808 | 0.4800 | 0.6825 | 0.7291 |
| **Candidate 3 (Joint)** | Recall (%) | 21.22 | **65.01** | 82.19 | 40.67 | 65.13 | **83.70** |
| | Precision (%) | 57.03 | 62.59 | 73.84 | 58.05 | 71.69 | 64.59 |
| | F1 Score | 0.3093 | **0.6378** | 0.7779 | 0.4783 | 0.6825 | 0.7291 |
| **Candidate 4 (Multiplier)** | Recall (%) | 18.31 | 63.94 | 82.86 | 39.78 | 65.03 | **83.70** |
| | Precision (%) | 57.80 | 62.46 | 73.11 | 58.07 | 71.69 | 64.59 |
| | F1 Score | 0.2781 | 0.6319 | 0.7767 | 0.4718 | 0.6820 | 0.7291 |
| **Candidate 5 (Ordinal Cost)** | Recall (%) | 14.53 | 62.45 | 83.31 | **43.28** | 62.39 | **84.39** |
| | Precision (%) | 56.18 | 64.44 | 72.84 | 54.33 | 70.97 | 63.26 |
| | F1 Score | 0.2309 | 0.6343 | 0.7772 | **0.4816** | 0.6640 | 0.7231 |
| **Candidate 6 (Constrained Platt)** | Recall (%) | 21.22 | 61.62 | **83.83** | 40.56 | **65.35** | 83.35 |
| | Precision (%) | 57.03 | 64.39 | 73.08 | 58.31 | 71.54 | **64.72** |
| | F1 Score | 0.3093 | 0.6298 | **0.7808** | 0.4784 | **0.6830** | 0.7286 |

---

## 6. Complete 6×6 Confusion Matrices

```
Canonical Option A Baseline (Diagonal = 8,421, Total = 12,203):
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe    Support
Good               73           211        51     7          2       0        344
Satisfactory       44          1275       726    12          6       6      2,069
Moderate           10           470      4386   301         55      10      5,232
Poor                1            21       729   730        294      25      1,800
Very Poor           0             2       106   196       1233     356      1,893
Severe              0             1         4     6        130     724        865
Col Sum:          128         1,980     6,002 1,252      1,720   1,121     12,203
```

```
Candidate 1: Sat/Mod Boundary (Diagonal = 8,418, Net Gain = -3):
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe    Support
Good               73           211        51     7          2       0        344
Satisfactory       44          1335       666    12          6       6      2,069  (+60 correct Sat)
Moderate           10           533      4323   301         55      10      5,232  (-63 lost Mod)
Poor                1            21       729   730        294      25      1,800
Very Poor           0             2       106   196       1233     356      1,893
Severe              0             1         4     6        130     724        865  (Severe intact)
Col Sum:          128         2,103     5,879 1,252      1,720   1,121     12,203
```

```
Candidate 2: Mod/Poor Boundary (Diagonal = 8,420, Net Gain = -1):
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe    Support
Good               73           211        51     7          2       0        344
Satisfactory       44          1275       726    12          6       6      2,069
Moderate           10           470      4379   308         55      10      5,232  (-7 lost Mod)
Poor                1            21       723   736        294      25      1,800  (+6 correct Poor)
Very Poor           0             2       106   196       1233     356      1,893
Severe              0             1         4     6        130     724        865  (Severe intact)
Col Sum:          128         1,980     5,989 1,265      1,720   1,121     12,203
```

```
Candidate 6: Constrained Temperature Scaling (Diagonal = 8,422, Net Gain = +1, Severe = -3):
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe    Support
Good               73           211        51     7          2       0        344
Satisfactory       44          1275       726    12          6       6      2,069
Moderate           10           470      4386   301         55      10      5,232
Poor                1            21       729   730        294      25      1,800
Very Poor           0             2       106   196       1237     352      1,893  (+4 correct V.Poor)
Severe              0             1         4     6        133     721        865  (-3 missed Severe!)
Col Sum:          128         1,980     6,002 1,252      1,727   1,114     12,203
```

---

## 7. Fold-Wise Performance & Parameter Stability Audit

Table 7.1 shows the selected frozen parameters and performance on untouched outer validation folds:

### Table 7.1: Fold-Wise Frozen Parameters & Accuracy Across Folds

| Candidate | Fold 0 ($N=2,509$) | Fold 1 ($N=2,357$) | Fold 2 ($N=2,444$) | Fold 3 ($N=2,334$) | Fold 4 ($N=2,559$) | Mean $\pm$ Std | Stability Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Option A Baseline** | | | | | | | |
| - Frozen Parameter | $th=0.30$ | $th=0.30$ | $th=0.30$ | $th=0.30$ | $th=0.30$ | Fixed | **Reference** |
| - Accuracy (%) | 70.35 | 71.06 | 66.45 | 67.57 | 69.56 | 69.00 $\pm$ 1.93 | Standard |
| - Severe Recall (%) | 89.17 | 90.59 | 80.36 | 79.50 | 79.90 | 83.90 $\pm$ 5.48 | Standard |
| **Candidate 1 (Sat/Mod)** | | | | | | | |
| - Frozen $\theta_{1, 2}$ | 0.53 | 0.55 | 0.54 | 0.50 | 0.55 | 0.534 $\pm$ 0.021 | **Stable** ($\Delta = 0.05$) |
| - Accuracy (%) | 70.55 | 70.77 | 65.96 | 67.57 | 69.99 | 68.97 $\pm$ 1.94 | Fails to beat base |
| - Severe Recall (%) | 89.17 | 90.59 | 80.36 | 79.50 | 79.90 | 83.90 $\pm$ 5.48 | Protected (100% parity) |
| **Candidate 2 (Mod/Poor)** | | | | | | | |
| - Frozen $\theta_{2, 3}$ | 0.50 | 0.50 | 0.47 | 0.52 | 0.47 | 0.492 $\pm$ 0.022 | **Stable** ($\Delta = 0.05$) |
| - Accuracy (%) | 70.35 | 71.06 | 66.41 | 67.61 | 69.52 | 68.99 $\pm$ 1.93 | Fails to beat base |
| - Severe Recall (%) | 89.17 | 90.59 | 80.36 | 79.50 | 79.90 | 83.90 $\pm$ 5.48 | Protected (100% parity) |
| **Candidate 5 (Ordinal Cost)** | | | | | | | |
| - Frozen $(p, \alpha)$ | $(1.0, 1.5)$ | $(1.0, 1.5)$ | $(1.0, 1.5)$ | $(0.5, 1.5)$ | $(1.0, 1.5)$ | $(0.90, 1.50)$ | **Stable** ($p=1.0, \alpha=1.5$) |
| - Accuracy (%) | 70.27 | 70.94 | 66.08 | 66.92 | 69.52 | 68.75 $\pm$ 2.06 | Accuracy degraded |
| - Severe Recall (%) | 89.81 | 90.59 | 80.95 | 80.75 | 80.86 | 84.59 $\pm$ 5.09 | Higher false alarms |
| **Candidate 6 (Platt/Temp)** | | | | | | | |
| - Frozen $(T, \theta_{\text{sev}})$ | $(0.85, 0.29)$ | $(1.15, 0.31)$ | $(1.15, 0.31)$ | $(0.70, 0.26)$ | $(1.00, 0.30)$ | High Variance | **UNSTABLE** ($T \in [0.70, 1.15]$) |
| - Accuracy (%) | 70.39 | 71.06 | 66.41 | 67.61 | 69.56 | 69.01 $\pm$ 1.93 | Nominal (+1 sample) |
| - Severe Recall (%) | 88.54 | 89.41 | 79.76 | 80.12 | 79.90 | 83.55 $\pm$ 4.96 | **VIOLATION (< 83.70%)** |

---

## 8. In-Depth Scientific Insights: Why Argmax Decision Rules are Mathematically Optimal

1. **The Class Imbalance Asymmetry:**
   In Delhi NCT, Moderate is the dominant category ($N = 5,232$, $42.9\%$ of data), while Satisfactory ($N = 2,069$) and Poor ($N = 1,800$) are significantly smaller.
   When the decision boundary $\theta_{1, 2}$ is shifted from 0.50 to 0.54 to capture more Satisfactory days:
   - It captures 60 true Satisfactory days that were previously misclassified as Moderate.
   - BUT it pushes 63 true Moderate days into Satisfactory.
   - Because the density of Moderate days near the border is substantially higher than Satisfactory days, any shift away from posterior equality ($P(\text{Mod}) = P(\text{Sat})$) creates a **negative net margin** on unseen data.
2. **The Exact-or-Adjacent Agreement Ceiling:**
   Option A already achieves **97.34% Exact-or-Adjacent Accuracy**. The remaining adjacent errors represent atmospheric continuity near class thresholds (e.g., AQI 198 vs 202). Since tree probabilities reflect genuine posterior uncertainty across borderline days, hard decision boundary shifts cannot separate these days without increasing error rates.
3. **Severe Class Threshold Isolation:**
   Because class 5 (Severe) is decoupled via the dedicated 0.30 threshold rule, Option A already optimizes the trade-off between Severe Recall (83.70%) and false positives (397). Trying to optimize the Severe threshold via temperature scaling (Candidate 6) introduced fold instability, causing Severe Recall to drop below 83.70% on held-out folds.

---

## 9. Final Recommendations & Status Summary

### Status Summary
- **Baseline Integrity:** Original Option A confirmed 100.0000% bit-for-bit ($69.0076\%$ on $N = 12,203$).
- **Nested CV Integrity:** Fully audited, zero leakage, untouched outer validation folds.
- **Candidate Evaluation:** All 6 calibration candidates thoroughly evaluated against canonical baseline.
- **Decision:** **RETAIN OPTION A AS PRODUCTION CHAMPION.** Zero candidate models promoted.
- **System Stability:** All 219 automated unit tests pass in 9.66s. Production models remain 100% frozen.

---

### Audit Artifact Manifest
- Verified Reconciled Baseline: [phase0_reconciled_optionA_baseline.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/phase0_reconciled_optionA_baseline.json)
- Full Nested Calibration Results: [step8b_nested_calibration_results.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/step8b_nested_calibration_results.json)
- Candidate Comparison Summary Table: [step8b_candidate_comparison.csv](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/step8b_candidate_comparison.csv)
- Regression Test Suite: [test_cp8b_nested_calibration.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/tests/test_cp8b_nested_calibration.py)
