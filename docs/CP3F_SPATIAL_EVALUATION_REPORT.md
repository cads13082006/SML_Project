# Checkpoint 3-F (CP3-F) Final Execution & Scientific Report
## Spatial Evaluation Protocols, Leakage Audits, & Non-ML Baseline Benchmarking
**Project:** UrbanAirQualityPatternClassifier (Delhi NCT Air Pollution STAML Pipeline)  
**Date:** November 16, 2026  
**Git Baseline Commit:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (`main`, clean tracked tree)  
**Milestone Scope:** CP3-F ONLY (Spatial Evaluation Protocols & Non-ML Benchmarks). ML model training, hyperparameter tuning, and CP4 deployment held strictly.

---

## 1. Executive Summary

Checkpoint 3-F (CP3-F) establishes the **leakage-safe spatial and temporal evaluation protocols** and the **non-machine-learning empirical baselines** for the Delhi NCT Spatio-Temporal Air Quality Pattern Classifier. 

Standard random $K$-fold cross-validation in spatial and spatio-temporal domains produces severely inflated performance estimates due to **spatial autocorrelation leakage** (nearby stations providing near-identical simultaneous observations to train and test folds) and **temporal autocorrelation leakage** (same station on adjacent hours/days). CP3-F rigorously eliminates these failure modes through four independent, deterministic cross-validation and holdout protocols executed exclusively on authentic ground observations.

### Summary of Completed Objectives
1. **Evaluation Population Definition:** Filtered the authentic ground monitoring network to exactly **12,203 valid Delhi overpass station-days** ($N=12,203$) across **38 physical monitoring stations** (36 unique physical monitoring locations, accounting for collocated monitor pairs). Aya Nagar (`CPCB_DEL_004`, Haryana) is strictly excluded.
2. **Four Evaluation Protocols Implemented & Materialized:**
   - **Protocol A:** Station-Grouped 5-Fold Cross-Validation (collocated monitors grouped together; 0 station overlap).
   - **Protocol B:** Contiguous Geographic Spatial Blocks (5 geographic zones: Central, East, North, South, West; 0 block overlap).
   - **Protocol C:** Buffered Spatial Block Holdouts (5.0 km and 10.0 km exclusion buffers in metric Sinusoidal projection; minimum train-to-test distance strictly exceeds buffer threshold in all 10 configurations).
   - **Protocol D:** Temporal Out-of-Time Seasonal Holdouts (4 seasons, 365 calendar days; 0 date overlap).
3. **Non-ML Empirical Baselines Benchmarked:**
   - **IDW Spatial Baseline ($p=2.0$):** In Protocol A, IDW achieves $\text{MAE} = 33.63$ AQI, $R^2 = 0.8188$, Accuracy = $66.34\%$, Macro F1 = $0.5702$.
   - **Temporal Persistence Baseline ($AQI(t) = AQI(t-1)$):** Evaluated on 11,470 eligible paired observations ($93.99\%$ coverage), achieving $\text{MAE} = 53.54$ AQI, $R^2 = 0.5406$, Accuracy = $53.15\%$, Macro F1 = $0.4556$.
   - **Climatological Mean Baselines:** Train-only monthly mean ($\text{MAE} = 55.88$ AQI, $R^2 = 0.5747$) and global mean ($\text{MAE} = 95.46$ AQI, $R^2 = -0.0006$).
4. **Buffer Sensitivity Quantification:** IDW spatial MAE degrades systematically as buffer increases (Block_Central: 5 km buffer $\text{MAE} = 36.61 \rightarrow$ 10 km buffer $\text{MAE} = 38.28$), demonstrating spatial decorrelation with distance.
5. **12-Point Scientific Leakage Audit:** 12 out of 12 audit checks **PASSED** ($100\%$).
6. **Automated Unit Test Suite:** 11/11 CP3-F tests **PASS**; full repository test suite (CP3-A through CP3-F) stands at **72/72 tests PASSING** ($100\%$).
7. **Git Baseline Integrity:** Zero commits, zero pushes. HEAD remains pinned to `68f74df8cdedd455576712d3c3b8af3ea7772b4f`.

---

## 2. Evaluation Population Provenance & Audit

All evaluation protocols operate on the **Delhi NCT Overpass Evaluation Population** derived from authentic CPCB/DPCC ground monitoring observations in 2023.

### Population Audit Metrics
| Attribute | Specification | Observed Count / Invariant | Status |
| :--- | :--- | :--- | :--- |
| Authentic CPCB/DPCC Stations | Total CAAQMS network in dataset | 39 stations | Verified |
| Aya Nagar (`CPCB_DEL_004`) | Located outside Delhi NCT boundary (Haryana) | Strictly Excluded (279 days excluded) | PASS |
| Eligible Delhi NCT Stations | Stations strictly inside NCT polygon | Exactly 38 stations | PASS |
| Collocated Monitoring Pairs | Distance $< 100$ meters | 2 pairs (Lodhi Road, Pusa) | Verified |
| Unique Physical Monitoring Sites | Independent physical monitoring locations | 36 distinct sites | Verified |
| Delhi Overpass Target Days | Valid hours $\ge 2$ in overpass window (12:00–14:00 IST) | Exactly 12,203 station-days | PASS |
| Valid Target AQI Range | Authentic NAQI physical boundaries | Min: 21.0, Max: 472.0, NaN: 0 | PASS |
| Associated Grid Cells Occupied | Unique master grid cells hosting monitors | 36 master grid cells | Verified |
| Unmonitored Grid Cells | Master grid cells without physical monitors | 3,079 cells ($100\%$ NaN target) | PASS |

### National Air Quality Index (NAQI) Class Distribution
The 12,203 evaluation target observations exhibit the following distribution across the 6 official Indian NAQI categories:

| NAQI Category | AQI Range | Sample Count ($N=12,203$) | Proportion ($\%$) | Physical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Good** | $0 - 50$ | 344 | $2.82\%$ | Minimal impact; clean post-monsoon days |
| **Satisfactory** | $51 - 100$ | 2,068 | $16.95\%$ | Minor breathing discomfort to sensitive people |
| **Moderate** | $101 - 200$ | 5,232 | $42.87\%$ | Breathing discomfort to people with asthma/heart disease |
| **Poor** | $201 - 300$ | 1,800 | $14.75\%$ | Breathing discomfort to most people on prolonged exposure |
| **Very Poor** | $301 - 400$ | 1,893 | $15.51\%$ | Respiratory illness on prolonged exposure |
| **Severe** | $401 - 500+$ | 866 | $7.09\%$ | Affects healthy people; serious impacts on sensitive groups |

---

## 3. Four Leakage-Safe Evaluation Protocols

### Protocol A: Station-Grouped 5-Fold Cross-Validation
- **Objective:** Evaluate model generalization to unseen spatial monitoring stations while eliminating spatial autocorrelation leakage.
- **Grouping Rule:** 38 stations are grouped into 5 folds. Crucially, **collocated station pairs are placed in the exact same fold**:
  - Lodhi Road: `CPCB_DEL_017` and `CPCB_DEL_018` are both assigned to **Fold 3**.
  - Pusa: `CPCB_DEL_030` and `CPCB_DEL_031` are both assigned to **Fold 2**.
- **Partition Summary:**
  - Fold 0: 8 test stations, 30 train stations $\rightarrow$ 2,509 test samples ($20.56\%$).
  - Fold 1: 8 test stations, 30 train stations $\rightarrow$ 2,357 test samples ($19.32\%$).
  - Fold 2: 7 test stations, 31 train stations $\rightarrow$ 2,444 test samples ($20.03\%$).
  - Fold 3: 7 test stations, 31 train stations $\rightarrow$ 2,334 test samples ($19.13\%$).
  - Fold 4: 8 test stations, 30 train stations $\rightarrow$ 2,559 test samples ($20.97\%$).
  - Total: Exactly 12,203 out-of-fold evaluated samples. Train/test station overlap $= 0$.

### Protocol B: Contiguous Geographic Spatial Blocks (5 Zones)
- **Objective:** Evaluate regional out-of-domain transfer and geographic generalization across Delhi NCT.
- **Partitioning:** Spatial partitioning in metric Sinusoidal projected coordinates (`sin_x`, `sin_y`):
  - **Block_Central:** 13 stations, 3,800 station-days ($31.14\%$). Includes core urban stations (Connaught Place, Mandir Marg, Lodhi Road, JLN Stadium).
  - **Block_East:** 6 stations, 1,950 station-days ($15.98\%$). Trans-Yamuna industrial/commercial sector (Anand Vihar, Vivek Vihar, Patparganj).
  - **Block_North:** 8 stations, 2,692 station-days ($22.06\%$). Northern agricultural/industrial fringe (Alipur, Bawana, Narela, Jahangirpuri).
  - **Block_South:** 5 stations, 1,717 station-days ($14.07\%$). Southern residential/suburban sector (Okhla, Siri Fort, Dr. Karni Singh).
  - **Block_West:** 6 stations, 2,044 station-days ($16.75\%$). Western transport corridors (Punjabi Bagh, Mundka, Dwarka, Najafgarh).
  - Train/test geographic block overlap $= 0$.

### Protocol C: Buffered Spatial Block Holdouts (5.0 km & 10.0 km)
- **Objective:** Strictly test spatial decay by enforcing a dead-zone buffer around the held-out geographic block. Training observations within the buffer distance are excluded from the training set.
- **Metric Coordinate Distance Calculation:** Euclidean distance is computed strictly in projected meters using the Sinusoidal projection:
  $$\text{dist}(s_1, s_2) = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2} \quad [\text{meters}]$$
- **Buffer Invariance Audit:**
  | Held-Out Block | Buffer ($d_{\text{buf}}$) | Held-Out Test Samples | Buffer-Excluded Samples | Train-Retained Samples | Observed Min Distance | Status |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **Block_Central** | 5.0 km | 3,800 | 2,662 | 5,741 | **5,491 m** ($> 5.0$ km) | PASS |
  | **Block_Central** | 10.0 km | 3,800 | 6,308 | 2,095 | **10,512 m** ($> 10.0$ km) | PASS |
  | **Block_East** | 5.0 km | 1,950 | 1,377 | 8,876 | **5,032 m** ($> 5.0$ km) | PASS |
  | **Block_East** | 10.0 km | 1,950 | 3,940 | 6,313 | **11,234 m** ($> 10.0$ km) | PASS |
  | **Block_North** | 5.0 km | 2,692 | 960 | 8,551 | **5,372 m** ($> 5.0$ km) | PASS |
  | **Block_North** | 10.0 km | 2,692 | 3,372 | 6,139 | **10,115 m** ($> 10.0$ km) | PASS |
  | **Block_South** | 5.0 km | 1,717 | 1,348 | 9,138 | **5,548 m** ($> 5.0$ km) | PASS |
  | **Block_South** | 10.0 km | 1,717 | 3,377 | 7,109 | **10,753 m** ($> 10.0$ km) | PASS |
  | **Block_West** | 5.0 km | 2,044 | 1,039 | 9,120 | **5,372 m** ($> 5.0$ km) | PASS |
  | **Block_West** | 10.0 km | 2,044 | 5,366 | 4,793 | **10,251 m** ($> 10.0$ km) | PASS |

### Protocol D: Temporal Out-of-Time Seasonal Holdouts
- **Objective:** Evaluate temporal out-of-time forecasting across distinct meteorological regimes without future information leakage.
- **Seasonal Partitions:**
  - **Winter (Jan 01 – Feb 28):** 59 calendar days, 2,096 station-days ($17.18\%$). Severe stagnation, shallow PBLH, biomass burning smoke.
  - **Pre-Monsoon (Mar 01 – May 31):** 92 calendar days, 3,267 station-days ($26.77\%$). High convective mixing, dust storms, elevated daytime temperatures.
  - **Monsoon (Jun 01 – Sep 30):** 122 calendar days, 3,709 station-days ($30.39\%$). Wet scavenging, deep PBLH, lowest annual AQI levels.
  - **Post-Monsoon (Oct 01 – Dec 31):** 92 calendar days, 3,131 station-days ($25.66\%$). Crop residue burning, nocturnal temperature inversions, extreme pollution episodes.
  - Train/test calendar date overlap $= 0$.

---

## 4. Non-ML Empirical Baseline Benchmarks

To establish rigorous scientific performance baselines, four non-machine-learning empirical predictors were evaluated across all protocols. In every case, predictors were computed **strictly from training fold data** without access to test fold ground targets.

### Baseline Definitions
1. **IDW Spatial Baseline ($p=2.0$):**
   Predicts test station AQI using all active training stations on that date, weighted by inverse square Euclidean distance in projected meters:
   $$\hat{y}(s, t) = \frac{\sum_{j \in S_{\text{train}, t}} d_{j}^{-2} y(j, t)}{\sum_{j \in S_{\text{train}, t}} d_{j}^{-2}}$$
2. **Temporal Persistence Baseline:**
   Predicts station AQI using the same station's observed AQI on the previous calendar day:
   $$\hat{y}(s, t) = y(s, t-1)$$
3. **Climatological Monthly Mean Baseline:**
   Predicts station AQI using the training fold's historical mean AQI for the target calendar month:
   $$\hat{y}(s, t) = \bar{y}_{\text{train}, \text{month}(t)}$$
4. **Climatological Global Mean Baseline:**
   Predicts station AQI using the global scalar mean of all training fold observations:
   $$\hat{y}(s, t) = \bar{y}_{\text{train}}$$

---

### Comparative Benchmark Results Table

| Protocol & Partition | Baseline Predictor | $N_{\text{eval}}$ | MAE (AQI) | RMSE (AQI) | Bias (AQI) | $R^2$ | MedAE (AQI) | Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Protocol A: Station-Grouped CV (Pooled)** | **IDW Spatial ($p=2$)** | 12,203 | **33.63** | **44.82** | **-0.29** | **0.8188** | **24.58** | **66.34%** | **0.5702** | **0.6558** |
| Protocol A: Station-Grouped CV (Pooled) | Temporal Persistence | 11,470 | 53.54 | 72.82 | -0.19 | 0.5406 | 37.00 | 53.15% | 0.4556 | 0.5284 |
| Protocol A: Station-Grouped CV (Pooled) | Monthly Climatology | 12,203 | 55.88 | 70.08 | -0.06 | 0.5747 | 45.47 | 51.45% | 0.2963 | 0.4357 |
| Protocol A: Station-Grouped CV (Pooled) | Global Climatology | 12,203 | 95.46 | 107.59 | 0.03 | -0.0006 | 85.34 | 42.87% | 0.1000 | 0.2575 |
| **Protocol B: Spatial Blocks (Pooled)** | **IDW Spatial ($p=2$)** | 12,203 | **33.86** | **44.11** | **-1.32** | **0.8245** | **25.29** | **65.67%** | **0.5486** | **0.6508** |
| Protocol B: Spatial Blocks (Pooled) | Temporal Persistence | 11,470 | 53.54 | 72.82 | -0.19 | 0.5406 | 37.00 | 53.15% | 0.4556 | 0.5284 |
| Protocol B: Spatial Blocks (Pooled) | Monthly Climatology | 12,203 | 55.92 | 70.06 | -0.12 | 0.5750 | 45.81 | 51.22% | 0.2962 | 0.4344 |
| Protocol B: Spatial Blocks (Pooled) | Global Climatology | 12,203 | 95.48 | 107.56 | -0.06 | -0.0001 | 85.34 | 42.87% | 0.1000 | 0.2575 |
| **Protocol C: Buffered 5.0 km (Mean)** | **IDW Spatial ($p=2$)** | 2,441 | **33.38** | **43.76** | **-1.42** | **0.8272** | **24.52** | **65.48%** | **0.5419** | **0.6479** |
| Protocol C: Buffered 5.0 km (Mean) | Monthly Climatology | 2,441 | 55.52 | 69.91 | -0.15 | 0.5767 | 45.38 | 51.32% | 0.2963 | 0.4351 |
| **Protocol C: Buffered 10.0 km (Mean)**| **IDW Spatial ($p=2$)** | 2,441 | **34.53** | **45.02** | **-1.78** | **0.8171** | **25.35** | **64.15%** | **0.5309** | **0.6384** |
| Protocol C: Buffered 10.0 km (Mean) | Monthly Climatology | 2,441 | 55.44 | 70.07 | -0.08 | 0.5749 | 45.31 | 51.39% | 0.2983 | 0.4362 |
| **Protocol D: Seasonal Holdouts (Mean)** | Concurrent IDW | 3,051 | 34.79 | 45.28 | -0.21 | 0.5958 | 25.10 | 65.97% | 0.4501 | 0.6512 |
| Protocol D: Seasonal Holdouts (Mean) | Temporal Persistence | 2,868 | 56.37 | 75.82 | -0.15 | 0.0617 | 39.00 | 51.82% | 0.3815 | 0.5147 |
| Protocol D: Seasonal Holdouts (Mean) | Monthly Climatology | 3,051 | 113.79 | 134.22 | 90.11 | -2.0570 | 108.32 | 17.43% | 0.0479 | 0.1248 |

---

### Key Scientific Insights from Benchmarks
1. **Spatial IDW vs Temporal Persistence:**
   Simultaneous spatial interpolation ($R^2 \approx 0.82$, $\text{MAE} \approx 33.6$) dramatically outperforms temporal persistence ($R^2 \approx 0.54$, $\text{MAE} \approx 53.5$). This demonstrates that in urban Delhi, spatial coherence across monitoring stations on the same day is significantly stronger than day-to-day temporal autocorrelation at an individual station.
2. **Buffer Distance Sensitivity:**
   Enforcing a 10 km exclusion buffer around held-out blocks increases IDW spatial MAE from **33.38 AQI (5 km)** to **34.53 AQI (10 km)** and reduces Macro F1 from $0.5419$ to $0.5309$. In Block_Central (the dense core of Delhi), the 10 km buffer excludes all but 1–6 peripheral stations, raising MAE to $38.28$ AQI.
3. **Out-of-Time Seasonal Forecasting Barrier:**
   When forecasting into held-out seasons (Protocol D), static climatology collapses completely ($R^2 = -2.057$, $\text{MAE} = 113.79$) because Delhi air pollution exhibits extreme seasonal non-stationarity (monsoon clean air vs post-monsoon extreme smog). This proves that **static climatology cannot capture regime shifts**, establishing the clear necessity for multi-modal machine learning models (CP4) driven by real-time satellite and meteorological observations.

---

## 5. Comprehensive 12-Point Scientific Leakage Audit

A comprehensive automated audit was developed and executed to enforce complete isolation and data hygiene across all split tables, baseline models, and features.

```
======================================================================
STARTING CP3-F 12-POINT SCIENTIFIC LEAKAGE AUDIT
======================================================================
Check 01 - Station Overlap: PASS (0 station overlap in all folds)
Check 02 - Block Overlap: PASS (0 block overlap)
Check 03 - Temporal Date Overlap: PASS (0 date overlap across seasons)
Check 04 - Duplicate Station-Dates: PASS (0 duplicates)
Check 05 - Duplicate Cell-Dates: PASS (0 duplicates)
Check 06 - Buffer Distance Invariance: PASS (all min distances > buffer threshold)
Check 07 - Target Validity: PASS (0 missing/negative/inf targets in 12,203 samples)
Check 08 - Unmonitored Cell Leakage: PASS (3,079 cells unmonitored with 100% NaN)
Check 09 - No IDW in Ground Truth: PASS (exact match with raw hourly CPCB observations)
Check 10 - Satellite Target Independence: PASS (AOD corr=0.6403, NO2 corr=0.4734)
Check 11 - Feature Construction Leakage: PASS (38 clean candidate predictor features)
Check 12 - Fold-Level Parameter Isolation: PASS (all protocols isolated)
======================================================================
LEAKAGE AUDIT COMPLETE: 12/12 CHECKS PASSED
Saved audit report: outputs/metrics/leakage_audit_results.json
======================================================================
```

### Audit Invariant Verification Details
- **Check 01 (Station Overlap):** In Protocol A, `set(train_stations) & set(test_stations) == set()` for all 5 folds. Overlap $= 0$.
- **Check 02 (Block Overlap):** In Protocol B, each of the 5 contiguous zones contains unique stations with zero overlap.
- **Check 03 (Date Overlap):** In Protocol D, each season spans strictly disjoint calendar date sets. Overlap $= 0$.
- **Check 04 & 05 (Duplicate Keys):** Exactly 0 duplicate `(station_id, date)` rows in evaluation population and 0 duplicate `(cell_id, date)` rows in grid targets and master panel.
- **Check 06 (Buffer Invariance):** For all 10 buffered configurations (5 blocks $\times$ 2 buffer distances), Euclidean distance from every retained training station to every test station strictly exceeds $5,000$ m and $10,000$ m. Violations $= 0$.
- **Check 07 (Target Validity):** Zero `NaN`, `None`, negative, or infinite values in the 12,203 evaluation target rows.
- **Check 08 (Unmonitored Cell Leakage):** Exactly 3,079 master grid cells out of 3,116 cells ($98.81\%$) have $100\%$ `NaN` ground target labels on all 365 calendar days ($1,123,835$ unlabelled cell-days). Evaluation population stations strictly map only to monitored cells.
- **Check 09 (No IDW in Ground Truth):** Ground target values match the mean of raw hourly CPCB overpass observations with maximum difference $< 1 \times 10^{-4}$. Zero synthetic or interpolated values exist in the ground truth.
- **Check 10 (Satellite Independence):** Correlation between ground AQI and satellite features is physical ($\text{AOD } r=0.6403$, $\text{NO}_2\text{ } r=0.4734$), confirming target independence ($\ne 1.0$).
- **Check 11 (Feature Construction):** All 38 candidate predictive features in the master panel are derived purely from satellite sensors, MERRA-2 assimilation, and geography. Zero target leakage.
- **Check 12 (Parameter Isolation):** Climatological means, IDW weights, and persistence predictors were computed strictly per-fold without global test set leakage.

---

## 6. Generated Visualizations

Four high-resolution scientific figures were generated and verified in `outputs/figures/`:

1. **`outputs/figures/spatial_fold_map.png` (443.14 KB):**
   - High-resolution map showing Delhi NCT polygon and 38 monitoring stations colored by Fold 0 through Fold 4.
   - Annotations highlight the collocated monitor pairs (Lodhi Road and Pusa), visually demonstrating that collocated stations share the exact same fold color.
2. **`outputs/figures/spatial_block_map.png` (545.67 KB):**
   - Map of Delhi NCT partitioned into 5 contiguous geographic blocks: Central (pink), East (cyan), North (green), South (orange), and West (blue).
   - Annotates each station with its short name and lists station count and sample size per zone.
3. **`outputs/figures/buffer_holdout_map.png` (580.12 KB):**
   - Side-by-side dual panel illustrating the 5.0 km and 10.0 km buffer exclusion protocols for Block_Central.
   - Distinguishes held-out test stations (red circles), buffer-excluded stations (orange triangles), and retained training stations (green squares).
4. **`outputs/figures/evaluation_class_distribution.png` (229.29 KB):**
   - Three-panel figure visualizing the percentage distribution of the 6 NAQI categories across:
     - Panel A: Protocol A cross-validation folds (Fold 0 through Fold 4).
     - Panel B: Protocol B spatial blocks (Central, East, North, South, West).
     - Panel C: Protocol D seasons (Winter, Pre-Monsoon, Monsoon, Post-Monsoon).
   - Uses official CPCB NAQI color codes (Green, Light Green, Soft Yellow, Soft Orange, Red, Maroon).

---

## 7. Automated Test Suite Results

The automated unit test suite `tests/test_cp3f_evaluation_protocols.py` covers all core invariants of CP3-F:

```
Ran 11 tests in 3.189s
OK
```

The full repository test suite was executed to ensure zero regressions across all historical checkpoints:

```
Ran 72 tests in 11.912s
OK
```

| Checkpoint | Test Module | Test Count | Status |
| :--- | :--- | :---: | :---: |
| **CP3-A** | `tests/test_cp3a_master_grid.py` | 10 | PASS |
| **CP3-B** | `tests/test_cp3b_satellite_attribution.py` | 10 | PASS |
| **CP3-B.1** | `tests/test_cp3b1_footprint_recovery.py` | 9 | PASS |
| **CP3-C** | `tests/test_cp3c_ground_targets.py` | 10 | PASS |
| **CP3-D** | `tests/test_cp3d_merra2_attribution.py` | 11 | PASS |
| **CP3-E** | `tests/test_cp3e_master_panel.py` | 11 | PASS |
| **CP3-F** | `tests/test_cp3f_evaluation_protocols.py` | 11 | PASS |
| **Total** | **Full Repository Test Suite** | **72 tests** | **100% PASS** |

---

## 8. Performance Benchmark Baseline for Future Models (CP4)

For future spatio-temporal machine learning models (Random Forest, XGBoost, LightGBM, STGCN) developed in Checkpoint 4, the **minimum benchmark targets** established by CP3-F are:

1. **Protocol A (Station-Grouped 5-Fold Spatial Generalization):**
   - Must beat IDW Spatial Baseline: $\mathbf{\text{MAE} < 33.63\text{ AQI}}$, $\mathbf{R^2 > 0.8188}$, $\mathbf{\text{Accuracy} > 66.34\%}$, $\mathbf{\text{Macro F1} > 0.5702}$.
   - Must beat Temporal Persistence Baseline: $\text{MAE} < 53.54\text{ AQI}$, $R^2 > 0.5406$.
2. **Protocol B (Regional Generalization Across Geographic Blocks):**
   - Must beat IDW Spatial Baseline: $\mathbf{\text{MAE} < 33.86\text{ AQI}}$, $\mathbf{R^2 > 0.8245}$, $\mathbf{\text{Macro F1} > 0.5486}$.
3. **Protocol C (Buffered Generalization Beyond 5 km & 10 km):**
   - Must beat Buffered IDW: $\text{MAE} < 33.38\text{ AQI}$ (5 km) and $\text{MAE} < 34.53\text{ AQI}$ (10 km).
4. **Protocol D (Out-of-Time Seasonal Forecasting):**
   - Must dramatically outperform Seasonal Climatology ($\text{MAE} = 113.79$, $R^2 = -2.057$) and Temporal Persistence ($\text{MAE} = 56.37$, $R^2 = 0.0617$).

---

## 9. Limitations & Boundary Conditions

1. **Network-Dependent IDW Baseline:** The IDW spatial baseline assumes simultaneous observations from other active stations on the same day. It cannot generate predictions during network-wide server outages or for historical dates where zero stations were operational.
2. **Peripheral Density Asymmetry:** Delhi's CAAQMS network is heavily concentrated in Central and Trans-Yamuna Delhi. A 10 km buffer around Central Delhi excludes over $80\%$ of Delhi's monitoring network, leaving only 1 to 6 peripheral stations. Future spatial models should evaluate both unbuffered and 5 km buffered protocols to balance spatial decorrelation against severe sample sparsity.
3. **Continuous Ground Coverage Constraint:** Ground monitors directly cover only 36 out of 3,116 master grid cells ($1.16\%$). Evaluation metrics strictly evaluate model skill at monitored locations. Out-of-station grid inference (CP4) will rely on the spatial transferability validated under Protocol A and Protocol B.

---

## 10. Git Baseline & Scope Adherence Verification

- **Git HEAD SHA:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (`main`, clean tracked tree).
- **Git Commit / Push Count:** Exactly **0 commits, 0 pushes**.
- **Scope Guard Adherence:** CP3-F executed in full. CP3-G and CP4 (machine learning model development, hyperparameter tuning, model deployment) remain strictly held pending user authorization.
