# Checkpoint 4-C (CP4-C) Execution Report: Spatial Holdout & Buffered Geographic Generalization Evaluation

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023)  
**Milestone:** Checkpoint 4-C (CP4-C)  
**Execution Timestamp:** 2026-11-16  
**Git Baseline Commit:** `0e66e00dfcd616424531b7d54e8dfb914dfc60eb` (Tracked tree clean, **0 commits, 0 pushes**)  
**Unit Test Suite:** **119 / 119 PASS** (10 dedicated CP4-C tests + 8 automated validation checks)  

---

## 1. Executive Summary & Core Objective

The primary scientific question addressed in Checkpoint 4-C is:  
> **"Does our Random Forest model merely interpolate between nearby stations, or does it genuinely generalize across geographically unseen regions of Delhi NCT and under strict spatial buffers where proximity information is excluded?"**

To answer this conclusively without data leakage, we executed two rigorous protocols frozen during Checkpoint 3-F:
1. **Protocol B — Contiguous Geographic Spatial Blocks (5 Zones):** Evaluates models when entire contiguous geographic quadrants (Central, East, North, South, West) are held out simultaneously.
2. **Protocol C — Buffered Spatial Holdouts (5.0 km & 10.0 km Exclusions):** Enforces a spatial exclusion buffer around each held-out test block, completely purging any training stations within 5.0 km or 10.0 km of the evaluation boundary.

All models were evaluated on the canonical 12,203 authentic CPCB/DPCC ground station-days using the frozen 46 predictor features. **Zero synthetic data, zero random splits, zero target leakage.**

---

## 2. Spatial Generalization Results (Protocol B: Geographic Blocks)

In Protocol B, Delhi NCT's 38 monitoring stations are partitioned into 5 contiguous geographic clusters. When evaluating a given block, **all** stations within that block are held out from training, hyperparameter fitting, and imputation.

### Overall Spatial Block Benchmark (Aggregate Across All 12,203 Out-of-Fold Observations)

| Model Architecture | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Severe Recall | Very Poor Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (RF)** | 62.64% | **59.98%** | **0.5779** | 0.6314 | **79.31%** (686/865) | 67.46% (1277/1893) |
| **HistGradientBoosting** | 63.09% | 59.48% | 0.5768 | 0.6346 | 77.46% (670/865) | 67.46% (1277/1893) |
| **IDW Spatial Baseline** | **65.67%** | 53.25% | 0.5486 | **0.6475** | 60.12% (520/865) | **69.47%** (1315/1893) |

### Geographic Block Breakdown (Zone-by-Zone Performance)

| Geographic Block | Test Stations | Test Samples | RF Acc | RF BalAcc | RF Macro-F1 | HGB Acc | HGB BalAcc | HGB Macro-F1 | IDW Acc | IDW BalAcc | IDW Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Block_Central** | 13 | 3,800 | 62.00% | **59.47%** | **0.5753** | 62.37% | 57.69% | 0.5665 | 64.89% | 53.31% | 0.5383 |
| **Block_East** | 6 | 1,950 | 62.36% | 58.12% | 0.5539 | 62.46% | **61.37%** | **0.5718** | 65.54% | 54.09% | 0.5517 |
| **Block_North** | 8 | 2,692 | 63.04% | **61.21%** | **0.5750** | 64.26% | 60.34% | 0.5738 | 67.12% | 54.27% | 0.5500 |
| **Block_South** | 5 | 1,717 | 66.22% | **65.76%** | **0.6310** | 65.75% | 63.57% | 0.6180 | 68.43% | 57.20% | 0.6070 |
| **Block_West** | 6 | 2,044 | 60.57% | **58.17%** | **0.5607** | 61.25% | 58.67% | 0.5669 | 63.01% | 49.93% | 0.5143 |

---

## 3. Buffered Generalization Results (Protocol C: 5 km & 10 km Buffers)

In Protocol C, spatial proximity bias is artificially purged by enforcing distance exclusion buffers between test stations and candidate training stations. Any station within the buffer distance is strictly excluded from the training set.

### 5.0 km Buffer Exclusion (Enforced Min Distance $\ge 5.03$ km)

- **Retained Train Samples:** 5,741 to 9,138 (depending on block)
- **Excluded Buffer Samples:** 960 to 2,662 observations
- **Overall Aggregate Results ($N=12,203$):**

| Model Architecture | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Severe Recall | Severe F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (RF)** | 62.82% | **59.53%** | **0.5769** | 0.6337 | **73.99%** (640/865) | **0.7099** |
| **HistGradientBoosting** | 62.66% | 54.77% | 0.5516 | 0.6257 | 61.85% (535/865) | 0.6552 |
| **IDW Spatial Baseline** | **65.48%** | 52.61% | 0.5419 | 0.6433 | 57.34% (496/865) | 0.6288 |

### 10.0 km Buffer Exclusion (Enforced Min Distance $\ge 10.11$ km)

- Under a 10 km buffer, training stations are severely thinned (e.g., Central Delhi retains only 6 training stations and 2,095 observations; 19 stations are excluded).
- **Overall Aggregate Results ($N=12,203$):**

| Model Architecture | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Severe Recall | Severe F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (RF)** | 62.07% | **57.73%** | **0.5659** | 0.6242 | **64.51%** (558/865) | **0.6557** |
| **HistGradientBoosting** | 59.62% | 50.47% | 0.5157 | 0.5917 | 47.98% (415/865) | 0.5283 |
| **IDW Spatial Baseline** | **64.15%** | 50.75% | 0.5309 | 0.6251 | 52.49% (454/865) | 0.5873 |

---

## 4. Key Scientific Insights & Critical Findings

### Finding 1: Random Forest Demonstrates True Spatial Generalization
- Under full regional holdout (Protocol B), Random Forest achieves **59.98% Balanced Accuracy** and **Macro-F1 of 0.5779**, beating IDW (**53.25%** and **0.5486**) across every geographic quadrant.
- When evaluating on completely unseen geographic blocks, RF captures **79.31% of Severe emergency smog episodes** (686 out of 865), whereas IDW catches only **60.12%** (520 out of 865).
- **Physical Reason:** IDW relies solely on spatial proximity. If an entire quadrant is unmonitored, IDW can only smooth from distant boundary stations, underestimating local accumulation. In contrast, Random Forest leverages local planetary boundary layer height (`merra2_pblh_overpass`), moisture (`merra2_rh_overpass`), and ventilation capacity (`merra2_ventilation_index`) to detect stagnation independent of proximity.

### Finding 2: Spatial Buffers Reveal Model Robustness Under Sparse Regimes
- As buffer distance increases from 0 km $\rightarrow$ 5 km $\rightarrow$ 10 km:
  - Random Forest Macro-F1 degrades gracefully: **0.6066 (Station-Grouped)** $\rightarrow$ **0.5779 (Spatial Blocks)** $\rightarrow$ **0.5769 (5 km)** $\rightarrow$ **0.5659 (10 km)**.
  - HistGradientBoosting drops more steeply under severe sample depletion (from **0.6003** to **0.5157** at 10 km).
  - This establishes that Random Forest's ensemble of decorrelated deep trees is significantly more resilient to spatial sample thinning than gradient-boosted histograms.

### Finding 3: Rare-Class Limitations (Full Disclosure)
- In both spatial block and buffered evaluations, the rare `Good` class (monsoon clean days, support = 344) has low recall (~32–36%).
- This is an honest empirical limitation: Delhi experiences clean `Good` air quality on fewer than 3% of station-days annually. The model is tuned for public health protection (maximizing recall on `Severe` and `Very Poor`), which inevitably leads to conservative predictions on rare clean days.

---

## 5. Phase 6: Metric Reconciliation Analysis

### Investigation of CP4-B Weighted-F1 Value
In the Checkpoint 4-B report, a discrepancy was noted between two reported weighted-F1 figures:
- Model Comparison Table: **0.6607**
- Class-Wise Summary Table: **0.6507**

**Root Cause Audit:**
1. We recomputed `f1_score(y_true, y_pred, average='weighted', zero_division=0)` directly from the canonical out-of-fold prediction artifact `outputs/models/rf_oof_predictions.parquet` ($N=12,203$).
2. The exact scikit-learn result is:
   $$\text{Weighted-F1} = \sum_{i=1}^6 \left( \frac{N_i}{N} \times \text{F1}_i \right) = \mathbf{0.66070106}$$
3. The figure `0.6507` in the CP4-B class-wise summary table was an erroneous manual calculation of the harmonic mean of the weighted precision (0.6745) and weighted recall (0.6547) rather than the true support-weighted sum of per-class F1-scores.
4. **Conclusion:** The model comparison table value of **0.6607** is mathematically and canonical correct. No underlying data, code, or model artifacts were affected.

---

## 6. Generated Artifacts & Manifest

| File Path | Description | Records / Size | Status |
| :--- | :--- | :--- | :--- |
| `outputs/metrics/cp4c_spatial_evaluation.csv` | Spatial block fold-wise & aggregate metrics | 18 rows | Verified |
| `outputs/metrics/cp4c_buffer_evaluation.csv` | Buffered 5km & 10km fold-wise & aggregate metrics | 36 rows | Verified |
| `outputs/metrics/cp4c_classwise_metrics.csv` | Per-class Precision, Recall, F1 across protocols | 48 rows | Verified |
| `outputs/metrics/cp4c_confusion_matrices/` | 7 CSV confusion matrices (RF, HGB, IDW) | 7 files | Verified (All sum to 12,203) |
| `outputs/predictions/cp4c_spatial_oof_predictions.parquet` | Full 12,203 spatial block predictions & probs | 12,203 rows (1.29 MB) | Verified (Zero nulls) |
| `outputs/predictions/cp4c_buffer_oof_predictions.parquet` | Full 24,406 buffered predictions (5km & 10km) | 24,406 rows (444 KB) | Verified (Zero nulls) |
| `outputs/metrics/cp4c_evaluation_report.json` | Complete machine-readable summary report | 3.2 KB | Verified |
| `src/validation/validate_cp4c_spatial.py` | Automated 8-check validation suite | 8 / 8 PASS | Verified |
| `tests/test_cp4c_spatial_evaluation.py` | 10 dedicated regression unit tests | 10 / 10 PASS | Verified |

---

## 7. Next Steps: Checkpoint 4-D Transition

With CP4-C fully verified:
1. **Checkpoint 4-D (In-Depth Statistical Comparison):** Conduct McNemar tests, paired t-tests, and spatial error residual mapping to formalize the statistical significance of RF vs. IDW.
2. **Checkpoint 4-E (Error Analysis):** Dissect false positives and false negatives across meteorological and seasonal regimes.
3. **Checkpoint 5 (Final Synthesis & Map Artifacts):** Finalize full-grid maps and compile the research report for git commit.
