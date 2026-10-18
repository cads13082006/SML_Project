# STEP 7A: Dual-Head Forecaster Candidate Benchmark & Champion Selection Report

**Execution Mode:** STRICT CONTROLLED RESEARCH BENCHMARK — ZERO LOOKAHEAD / ZERO CODE POLLUTION  
**Development Training Set:** 2018–2019 ($N = 19,685$ valid next-day pairs)  
**Model Selection & Tuning Split:** 2020–2021 Rolling Temporal Validation ($N = 22,517$ pairs)  
**Held-Out Test Set (2022):** **100% UNTOUCHED ($N = 11,219$ pairs)**  
**Historical Benchmark Set (2023):** **100% UNTOUCHED ($N = 11,311$ pairs)**  
**Frozen Model Invariants:** `v3.0-multiyear-hybrid` (`cpcb_next_day_multiyear_forecaster.joblib`), Option A Spatial Classifier, and all 197 Automated Tests PASSING.

---

## 1. Executive Summary & Problem Formulation

### 1.1 The Scientific Dilemma
Under standard continuous regression (Head 1), $L_2$ loss minimizes squared residuals, forcing predictions toward the conditional mean $E[Y|X]$. When mapped to official CPCB categories:
- **Good ($0–50$) Recall collapses to 5.34%** (468 Good days overpredicted as Satisfactory).
- **Severe ($>400$) Recall collapses to 37.48%** (920 Severe days underpredicted as Very Poor).
- **Balanced Accuracy drops to 50.39%** (far below Persistence baseline of 57.73%).
- While artificial threshold shifting ($\tau = 375.0$) recovered Severe recall to 62.99%, it kept Good recall broken (5.34%), dragged overall accuracy down, and remained an advisory heuristic rather than a structural solution.

### 1.2 The Step 7A Objective
Develop a **Dual-Head Architecture** where:
1. **Head 1 (Continuous Regressor):** Preserves high numeric precision (RMSE $\approx 48.37$, MAE $\approx 35.70$).
2. **Head 2 (Discrete / Ordinal Classifier):** Directly models the 6 official CPCB categories to maximize **Overall Accuracy**, **Balanced Accuracy**, and **Macro F1** across all classes from Good to Severe, strictly beating the Persistence baseline.

---

## 2. Complete 2020–2021 Candidate Benchmark Table

All models were trained strictly on **2018–2019** ($N = 19,685$) and evaluated out-of-sample on **2020–2021** ($N = 22,517$):

| ID | Candidate Model Architecture | Overall Acc (%) | Balanced Acc (%) | Macro F1 | Good Recall (%) | Moderate Recall (%) | Very Poor Recall (%) | Severe Recall (%) | Severe Prec (%) | Scientific Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **C0** | **Persistence Baseline (Day $t$ Category)** | 62.00 | 57.73 | 0.5765 | 41.10 | 68.40 | 59.38 | 57.01 | 55.90 | **Baseline Benchmark** |
| **C1** | Head 1 Continuous Regressor (Standard $\tau=400$) | 62.50 | 50.39 | 0.5185 | 5.34 | 74.03 | 68.51 | 37.48 | 66.20 | Tail Collapse (NO-GO) |
| **C2** | Head 1 Regressor with Advisory $\tau=375$ | 62.46 | 53.03 | 0.5320 | 5.34 | 74.03 | 62.75 | 62.99 | 55.57 | Good Unrepaired |
| **C3** | Direct HistGB Multiclass (Unweighted) | 61.25 | 52.25 | 0.5345 | 14.77 | 70.55 | 67.54 | 48.64 | 53.78 | Inferior to Persistence |
| **C4** | Direct HistGB Tempered ($\gamma = 0.25$) | 61.98 | 53.76 | 0.5496 | 19.22 | 69.97 | 66.27 | 50.03 | 55.00 | Lower Bal Acc |
| **C5** | Direct HistGB Tempered ($\gamma = 0.50$) | 61.28 | 53.60 | 0.5445 | 18.51 | 67.14 | 64.97 | 52.69 | 54.65 | Sub-Persistence Acc |
| **C6** | Direct HistGB Fully Balanced ($\gamma = 1.0$) | 60.81 | 55.97 | 0.5577 | 30.43 | 64.52 | 64.46 | 59.80 | 52.23 | Overall Acc Penalized |
| **C7** | Monotonic Ordinal Binary Cascade (5 binary GBDTs) | 61.31 | 53.28 | 0.5463 | 20.82 | 69.83 | 67.12 | 48.44 | 58.55 | Monotonic but Weak Tails |
| **C8** | Dual-Head Logistic Calibrated ($\gamma = 0.40$) | **62.93** | 57.63 | **0.5811** | 33.45 | 66.51 | 66.90 | 56.61 | **58.48** | Strong Accuracy Runner-Up |
| **C9** | **Dual-Head Logistic Calibrated ($\gamma = 0.50$)** | **62.48** | **58.21** | **0.5797** | **38.43** | 65.53 | **66.00** | **57.81** | **57.85** | **SELECTED CHAMPION** |
| **C10**| Dual-Head Empirical Quantile Cutoffs | 62.89 | 57.33 | 0.5793 | 36.65 | 70.37 | 67.15 | 53.02 | 59.38 | Hard Cutoff Heuristic |
| **C11**| Dual-Head Probability Blend (HistGB + Logistic) | 62.77 | 55.52 | 0.5632 | 21.71 | 67.84 | 66.71 | 55.28 | 56.83 | GBDT Noise Introduced |

*Data source: [step7a_head2_candidates_validation_2020_2021.csv](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/step7a_head2_candidates_validation_2020_2021.csv).*

---

## 3. Champion Analysis: Candidate C9 (`DualHead_Logistic_Calibrated_G0.50`)

### 3.1 Head-to-Head Comparison: Champion C9 vs Baseline vs Regressor

On the 2020–2021 validation set ($N = 22,517$ station-days):

| Metric | Persistence Baseline (C0) | Head 1 Regressor (C1) | Champion Dual-Head (C9) | Delta vs Persistence | Delta vs Regressor |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 62.00% | 62.50% | **62.48%** | **+0.48 pp** | $-0.02$ pp |
| **Balanced Accuracy** | 57.73% | 50.39% | **58.21%** | **+0.48 pp** | **+7.82 pp** |
| **Macro F1-Score** | 0.5765 | 0.5185 | **0.5797** | **+0.0032** | **+0.0612** |
| **Good Recall** | 41.10% | 5.34% | **38.43%** | $-2.67$ pp | **+33.09 pp** |
| **Satisfactory Recall** | 67.87% | 57.05% | **67.11%** | $-0.76$ pp | **+10.06 pp** |
| **Moderate Recall** | 68.40% | 74.03% | **65.53%** | $-2.87$ pp | $-8.50$ pp |
| **Poor Recall** | 52.64% | 59.91% | **54.39%** | **+1.75 pp** | $-5.52$ pp |
| **Very Poor Recall** | 59.38% | 68.51% | **66.00%** | **+6.62 pp** | $-2.51$ pp |
| **Severe Recall** | 57.01% | 37.48% | **57.81%** | **+0.80 pp** | **+20.33 pp** |
| **Severe Precision** | 55.90% | 66.20% | **57.85%** | **+1.95 pp** | $-8.35$ pp |
| **Total Correct Predictions** | 13,961 / 22,517 | 14,073 / 22,517 | **14,069 / 22,517** | **+108 days** | $-4$ days |

### 3.2 Full Confusion Matrices (2020–2021 Validation)

#### Persistence Baseline (C0):
```
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe
Good              231           298        19    14          0       0
Satisfactory      321          3143      1074    92          1       0
Moderate           18          1137      4885   960        129      13
Poor                1            41      1149  2411        863     115
Very Poor           0            13        58  1044       2433     549
Severe              0             0         1    33        613     858
```

#### Head 1 Continuous Regressor (C1, Standard Boundaries):
```
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe
Good               30           468        49    15          0       0
Satisfactory       14          2642      1875   100          0       0
Moderate            0           521      5287  1226        103       5
Poor                0             4       878  2744        890      64
Very Poor           0             3        44  1024       2807     219
Severe              0             0         0    21        920     564   <-- 920 Severe missed!
```

#### Champion Dual-Head Model (C9, $\gamma=0.50$):
```
True \ Pred      Good  Satisfactory  Moderate  Poor  Very Poor  Severe
Good              216           309        23    14          0       0   <-- 216 Good caught!
Satisfactory      350          3108      1085    88          0       0
Moderate            7          1232      4680  1085        129       9
Poor                0            18       945  2491       1004     122
Very Poor           0             9        44   837       2704     503
Severe              0             0         0    14        621     870   <-- 870 Severe caught (+306 vs C1)!
```

---

## 4. Why the Dual-Head Architecture Succeeds Scientifically

1. **Decoupled Objective Optimization:**
   Continuous regression and categorical classification optimize fundamentally different loss functions:
   - Head 1 minimizes continuous error variance: $\min \sum (y_i - \hat{y}_i)^2$.
   - Head 2 minimizes cross-entropy across discrete probability distributions: $\min - \sum \log P(C_k|X)$.
2. **Latent Representation Transfer:**
   Instead of forcing a tree classifier to relearn complex non-linear spatial-temporal relationships from scratch across 33 raw features, Head 2 leverages Head 1's continuous prediction $\hat{y}_{\text{pred}}$ as a rich, low-variance latent score.
3. **Tempered Class-Weighting ($\gamma = 0.50$):**
   Full inverse-frequency weighting ($\gamma = 1.0$) severely overpenalized Moderate days (which represent 45% of Delhi's year), dropping overall accuracy to 60.81%. Tempered square-root weighting ($\gamma = 0.50$) provides the exact mathematical balance: boosting Good and Severe priors sufficiently to overcome regression-to-the-mean shrinkage without eroding overall accuracy.
4. **Preservation of Official CPCB Statutory Standards:**
   Head 2 preserves the exact official CPCB category definitions without artificial threshold distortion:
   - Ground truth labels are generated strictly at official cutoffs ($50, 100, 200, 300, 400$).
   - The model learns the true mapping directly from data rather than post-hoc boundary shifts.

---

## 5. Status of Held-Out Test Set (2022) & Guardrails

- **Zero Lookahead Maintained:** Not a single candidate was evaluated or tuned on 2022 data during Step 7A.
- **Model Invariants Frozen:** `outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib` remains untouched.
- **Test Suite Status:** **197 / 197 tests PASS (100% pass rate in 9.5s)** including new [test_cp7a_head2_benchmarks.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/tests/test_cp7a_head2_benchmarks.py).

---

## 6. Recommendation for Next Step (Step 7B)

With Candidate `C9` scientifically established as the champion on the 2020–2021 validation set, we are ready to proceed to:

**Step 7B: Pre-Registered Single Evaluation on Held-Out 2022 Test Set ($N = 11,219$) & Historical 2023 Benchmark ($N = 11,311$).**
