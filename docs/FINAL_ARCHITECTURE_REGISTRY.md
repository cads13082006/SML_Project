# FINAL ARCHITECTURE REGISTRY: UrbanAirQualityPatternClassifier

**Registry Version:** 1.0.0 (Production Freeze)  
**System Title:** Delhi NCT Spatio-Temporal Air Quality Classification & CAAQMS Station Forecasting System  
**Repository Branch:** `main` | **Git Commit HEAD:** `db073a7d4b02e157530d620252ef9f1a03050cce`  
**Test Suite Status:** **219 / 219 PASSING (100% Pass Rate)** across all unit tests in 9.71s.  
**Production State:** **100% FROZEN & UNMODIFIED — READ-ONLY INTEGRATION AUDITED**

---

## 1. System Architecture Overview

The `UrbanAirQualityPatternClassifier` is an academic and operational dual-module machine learning system designed to address the **98.8% ground air quality monitoring void** across the National Capital Territory (NCT) of Delhi (1,483 km²), as well as provide **station-level 24-hour advance warning** for severe smog episodes.

```
                                  URBAN AIR QUALITY PATTERN CLASSIFIER
                                                (Delhi NCT)
                                                     │
                 ┌───────────────────────────────────┴───────────────────────────────────┐
                 │                                                                       │
           MODULE 1: SPATIAL                                                     MODULE 2: TEMPORAL
     Delhi NCT Spatial Classifier                                        CAAQMS Next-Day Station Forecaster
                 │                                                                       │
    ┌────────────┴────────────┐                                             ┌────────────┴────────────┐
    │                         │                                             │                         │
[PRODUCTION]              [BASELINES]                                 [PRODUCTION]               [RESEARCH]
Option A ExtraTrees      Random Forest /                             v2.0 Strictly Causal       v3.0 Multi-Year Hybrid /
Threshold-Shifted (0.30) HistGradientBoosting                        HistGradientBoosting       v3.1 Dual-Head C9
(69.01% Acc, 83.70% Sev) (CP4 Baselines)                             (MAE 38.91, Acc 63.44%)    (Held-Out 2022 Research)
    │                                                                       │
    ▼                                                                       ▼
src/models/grid_predictor.py                                         src/models/cpcb_forecaster.py
    │                                                                       │
    └───────────────────────────────────┬───────────────────────────────────┘
                                        │
                                        ▼
                         STREAMLIT RESEARCH DASHBOARD
                             (app/streamlit_app.py)
                           7 Multi-Page Layout (Port 8501)
```

---

## 2. Production Model Registry

The models below represent the **active, production-deployed artifacts** currently wired into the application services and the Streamlit dashboard (`app/streamlit_app.py`).

| Component | Model Name | Version | Artifact Path | Size (MB) | SHA256 Checksum | Service Entrypoint | Target Variable | Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **Module 1 (Spatial)** | Option A Threshold-Shifted ExtraTrees | `v2.0-optionA-acc69.01` | `outputs/models/artifacts/optionA_thresh_shift_et_full_model.joblib` | 74.17 | `436bd7df1f516b152913137c4e0e586f0a0eff4aafb028d720af2ec10f254a38` | [grid_predictor.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/grid_predictor.py) (`predict_cell_day`) | CPCB NAQI Category (6 classes) at satellite overpass | **ACTIVE PRODUCTION CHAMPION** |
| **Module 2 (Temporal)** | CPCB Operational Forecaster | `v2.0-strictly-causal-histgb` | `outputs/models/artifacts/cpcb_next_day_operational_forecaster.joblib` | 0.11 | `c1f63e98df296ec847e2b7578949eba64c34b438cd2d74f65d887e661ebe6595` | [cpcb_forecaster.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/cpcb_forecaster.py) (`predict_station_next_day`) | 24-hr Mean Continuous AQI ($t+1$) & NAQI Category | **ACTIVE PRODUCTION FORECASTER** |
| **Module 2 (Fallback)** | CPCB Forecaster Fallback Copy | `v2.0-strictly-causal-histgb` | `outputs/models/artifacts/cpcb_next_day_forecaster.joblib` | 0.11 | `c1f63e98df296ec847e2b7578949eba64c34b438cd2d74f65d887e661ebe6595` | [cpcb_forecaster.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/cpcb_forecaster.py) (Fallback path) | 24-hr Mean Continuous AQI ($t+1$) & NAQI Category | **EXACT PRODUCTION FALLBACK** |
| **Module 2 (Oracle)** | Retrospective Reanalysis Oracle | `v1.0-retrospective-oracle` | `outputs/models/artifacts/retrospective_cpcb_oracle_forecaster.joblib` | 0.11 | `df895359c728e3bf0886fbf2900e4fbfa3c7a211823c9122969998f6c417dee3` | [cpcb_forecaster.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/cpcb_forecaster.py) (Oracle toggle) | Academic Upper-Bound ($t+1$ reanalysis oracle) | **ACADEMIC BENCHMARK** |

### 2.1 Module 1: Option A Production Spatial Classifier Details
- **Architecture:** `ExtraTreesClassifier(n_estimators=250, max_depth=16, min_samples_split=8, min_samples_leaf=4, random_state=42)` wrapped in `ThresholdShiftedClassifier(threshold=0.30, target_class_idx=5)`.
- **Decision Logic:**
  $$\text{If } P(\text{Severe}) \ge 0.30 \implies \text{Severe (Class 5)}, \quad \text{Else } \arg\max_{c < 5} P(c)$$
- **Feature Pipeline (46 Environmental Predictors):**
  - Spatial Coordinates & Geometry: `sinu_x_m`, `sinu_y_m`, `centroid_lat`, `centroid_lon`, `dist_to_delhi_centroid_km`, `nct_overlap_fraction` (6 features).
  - Temporal & Calendar Harmonics: `sin_doy`, `cos_doy`, `sin_month`, `cos_month`, `sin_dow`, `cos_dow`, `is_weekend`, `season_*` (9 features).
  - MERRA-2 Meteorology: PBL height (`overpass` & `daily_mean`), 2m temperature (`overpass` & `daily_mean`), 10m U/V wind vectors, wind speed, wind direction angles, ventilation index, relative humidity, specific humidity, surface pressure (15 features).
  - Satellite Remote Sensing: MODIS MAIAC AOD (0.47 µm, 0.55 µm, Angstrom exponent, coverage, pass count) & Sentinel-5P TROPOMI NO2 tropospheric column (area-weighted column, valid coverage, footprint count, mean QA) (10 features).
  - Missingness & Quality Masks: Binary observation indicators and missingness flags for MODIS and Sentinel-5P (6 features).
- **Evaluation Dataset:** Canonical STAML Panel ($N = 12,203$ station-days across 38 physical monitoring stations in 2023).
- **Validation Protocol:** Strict 5-Fold Station-Grouped Cross-Validation (collocated stations locked together; zero station leakage).
- **Validated Cross-Validation Performance:**
  - **Overall Accuracy:** $\mathbf{69.0076\%} \quad (\mathbf{69.01\%})$ ($8,421 / 12,203$ samples correct)
  - **Balanced Accuracy:** $\mathbf{59.3441\%}$
  - **Macro F1 Score:** $\mathbf{0.6017}$ | **Weighted F1 Score:** $\mathbf{0.6784}$
  - **Severe Recall:** $\mathbf{83.6994\%} \quad (\mathbf{83.70\%})$ ($724 / 865$ Severe episodes detected)
  - **Severe Precision:** $\mathbf{64.5852\%} \quad (\mathbf{64.59\%})$ ($724 / 1,121$ alarms verified)
  - **Severe False Positives:** $397$ across the entire calendar year
  - **Exact or Adjacent Class Agreement:** $\mathbf{97.3367\%} \quad (\mathbf{97.34\%})$

### 2.2 Module 2: Production Operational Forecaster Details
- **Architecture:** `HistGradientBoostingRegressor(max_iter=150, max_depth=6, min_samples_leaf=20, random_state=42)` pipeline with `SimpleImputer(strategy='median')`.
- **Target Definition:** CAAQMS 24-Hour Calendar-Day Mean Continuous Station AQI (00:00:00 to 23:59:59). *Explicitly distinct from the 4 PM CPCB Daily Bulletin AQI.*
- **Feature Pipeline (24 Strictly Causal Predictors):**
  - Past AQI Autoregressive Lags: `aqi_lag_0` (today's 24-hr mean), `aqi_lag_1` (yesterday), `aqi_lag_2` (2 days ago), `aqi_diff_1`, `aqi_diff_2` (5 features).
  - Rolling Statistical Windows: 3-day rolling mean, 7-day rolling mean, 7-day rolling standard deviation (3 features).
  - Network-Wide Spatial Context: Delhi network mean AQI, station deviation from network mean (2 features).
  - Strictly Past Meteorology ($\le t$): MERRA-2 PBLH, wind speed, ventilation index, lagged values, day-to-day rate of change (`delta_pblh_past`, `delta_wind_past`, `delta_vent_past`, `vent_ratio_past`), 2m temperature, specific humidity, surface pressure, relative humidity (12 features).
  - Temporal Harmonics: `sin_doy`, `cos_doy` (2 features).
  - **Future Reanalysis ($t+1$):** **ZERO.** Strictly causal.
- **Chronological Split:** Train: Jan–Sep 2023 | Validation: Oct 2023 | Held-Out Test: Nov–Dec 2023 (peak winter stubble smog).
- **Test Performance on Independent Winter Holdout (Nov–Dec 2023):**
  - **MAE:** $\mathbf{38.91}$ (vs Persistence Baseline $\mathbf{39.94}$)
  - **RMSE:** $\mathbf{53.23}$ (vs Persistence Baseline $\mathbf{56.39}$)
  - **$R^2$ Score:** $\mathbf{0.3727}$ (vs Persistence Baseline $\mathbf{0.2962}$)
  - **Categorical Accuracy:** $\mathbf{63.44\%}$
  - **Severe Recall:** $\mathbf{55.57\%}$

---

## 3. Research Model Registry (Frozen Benchmarks — Never Promoted)

The models below were developed during academic model improvement investigations (Steps 6G, 7A, 7B). **Per explicit user instructions, neither model was promoted to production or wired into the application services.**

| Research Candidate | Artifact Path / Registry ID | Model Architecture | Training Panel | Independent Evaluation Dataset | Performance vs Persistence | Production Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Multi-Year Hybrid Forecaster** (`v3.0`) | `outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib` (SHA256: `b520a9b7...`) | Ridge Delta Regressor + Sample-Weighted HistGB Ensemble (`0.5 / 0.5` blend) with calibrated severe threshold shift | 2018–2021 Multi-Year Panel ($N = 45,778$) | Held-Out 2022 ($N = 11,219$ pairs) & Benchmark 2023 ($N = 11,311$ pairs) | 2022: MAE 35.85 (vs 37.75), RMSE 48.94 (vs 52.49), Severe Recall 65.32% (vs 50.59%). Balanced Acc: 53.65% (vs 59.25%). | **FROZEN RESEARCH ARTIFACT** (Never promoted to dashboard) |
| **Dual-Head Champion** (`v3.1 C9`) | `outputs/tables/step7a_head2_candidates_validation_2020_2021.json` | Head 1: Ridge Numeric Regressor; Head 2: Direct Multi-Class HistGB with class-weighted ordinal penalties | Train 2018–2019; Tuned on Rolling Val 2020–2021 ($N = 23,761$) | Held-Out 2022 ($N = 11,219$ pairs) & Benchmark 2023 ($N = 11,311$ pairs) | 2022: MAE 35.36 (vs 37.75), RMSE 48.16 (vs 52.49), Overall Acc 62.41% (vs 61.68%), Severe Recall 57.96% (vs 50.59%). | **FROZEN RESEARCH CANDIDATE** (Never promoted to dashboard) |

---

## 4. Methodological Qualifications & Clarifications

1. **No Model is Bayes-Optimal:**
   Previous draft summaries loosely used the phrase "Bayes-optimal" to describe Option A's decision boundary. That characterization is formally retracted. Option A is an empirical tree ensemble trained on finite observational data with inherent estimation variance. The scientifically accurate description is: **Option A is the empirically best performing production candidate under all tested methodologies on the verified 5-fold cross-validation protocol**.
2. **Explicit Distinction of Evaluation Datasets:**
   - **Production Cross-Validation ($N = 12,203$):** Strict 5-fold station-grouped cross-validation across 38 Delhi NCT stations for calendar year 2023. Used for Module 1 Spatial Classifier.
   - **Independent Held-Out Evaluation ($N = 11,219$):** Full calendar year 2022 station-day pairs ($38$ stations), evaluated without prior parameter exposure. Used for Module 2 multi-year research benchmarking.
   - **Familiar Historical Benchmark ($N = 11,311$):** Calendar year 2023 evaluated with models trained on 2018–2021 to compare against existing 2023 single-year models.
3. **Data Availability & Non-Validation for 2024–2025:**
   - Multiyear ground records in `data/raw/ground_observations_multiyear/cpcb-aqi.parquet` end on **December 31, 2023**.
   - Zero authentic 2024 or 2025 CPCB ground station data, MODIS MAIAC AOD HDF files, Sentinel-5P NO2 swaths, or MERRA-2 meteorological rasters exist in the workspace.
   - **No independent validation on 2024–2025 data has been conducted or is claimed.**
4. **Forecaster Operational Timing (Early-Morning Nowcast / Forecast):**
   - The forecaster uses the full 24-hour continuous sensor average of day $t$ (00:00:00 to 23:59:59).
   - This full-day mean is compiled at **00:30 IST on the morning of calendar day $t+1$**.
   - Therefore, the operational prediction is issued at 00:30 IST on day $t+1$ for the calendar-day mean of day $t+1$. This is an **early-morning day-ahead nowcast / forecast**, NOT a forecast issued prior to the start of calendar day $t+1$.
5. **No Live Model Training in Dashboard:**
   - The Streamlit application performs zero live model training or hyperparameter optimization. All displayed predictions are generated by pre-fitted production artifacts or loaded from pre-computed analytical tables.

---

## 5. Dashboard Page-to-Service Mapping (7 Pages)

All pages are implemented in [app/streamlit_app.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/app/streamlit_app.py) and currently accessible live at `http://localhost:8501`:

| Page # | Page Title & Nav Label | Source Lines | Input Data / Precomputed Source | Active Model / Artifact Used | Interactive Controls | Primary Display Outputs | Known Operational Limitations |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `🏛️ Overview & Study Design` | Lines 330–545 | `outputs/models/*_metrics.json`, `outputs/tables/*.csv`, `data/.../delhi_staml_training_dataset.parquet` | Precomputed CP4 baseline summaries | None (Read-only overview) | 4 KPI Cards (98.8% void, 46 feats, 38 stations, 12,203 samples), Protocol A benchmarks, Table 1 inventory | Static descriptive view; no dynamic spatial inference. |
| **2** | `🗺️ Interactive Delhi Pollution Map` | Lines 546–808 | `outputs/predictions/delhi_grid_sample_dates.parquet`, `delhi_grid_monthly_summary.parquet`, `app/assets/*.png`, `delhi_nct_boundary.geojson` | Precomputed spatial inference slices (RF & HGB) | Model selector, Date selector (4 seasons), NAQI filter, Basemap selector, Layer toggles | Georeferenced Delhi master-grid map (1 km²), dominant category metrics, spatial agreement telemetry | Limited to pre-rendered representative seasonal dates and monthly composites for instant client rendering. |
| **3** | `📊 Model Performance & Benchmarks` | Lines 809–952 | `outputs/models/*_oof_predictions.parquet`, `outputs/tables/table3_*.csv`, `table4_*.csv`, `table6_*.csv`, `table7_*.csv` | Precomputed CP4 baseline OOF predictions | Metric selector, Confusion matrix display mode (Raw counts vs Recall %) | Grouped multi-metric comparison, 6-class precision/recall/F1, dual-mode confusion matrices, fold breakdown | Shows CP4 Random Forest vs HistGradientBoosting benchmarks. Option A production metrics housed on Page 6. |
| **4** | `🔍 Feature Attribution & Importance` | Lines 953–1044 | `outputs/models/rf_feature_importance.csv`, `outputs/tables/table8_feature_importance.csv` | Precomputed Random Forest importance scores | Physical domain filter, Importance metric toggle | Domain-grouped importance bar charts, Top-15 predictors table, non-causal machine learning disclaimer | Feature importances reflect tree split statistics; does not represent mechanistic atmospheric chemistry causality. |
| **5** | `📡 Ground Observations & Coverage` | Lines 1045–1200 | `data/.../delhi_staml_training_dataset.parquet`, `data/.../ground_station_targets_daily.parquet` | Certified CPCB observation records | Station selector, Season filter, Sorting order | 38-station monitoring directory, historical AQI rankings, annual valid observation counts, CPCB NAQI threshold bands | Limited to verified calendar year 2023 ground monitoring. |
| **6** | `🔮 Interactive Grid Prediction` | Lines 1201–1449 | `data/.../delhi_staml_full_grid_inference_2023.parquet`, `master_grid_geometry.parquet`, `ground_grid_targets_daily.parquet` | **Option A Production Champion** (`optionA_thresh_shift_et_full_model.joblib`), CP4 RF, CP4 HGB | Locality/Landmark presets (14 landmarks), Custom Cell ID input, Calendar Date in 2023, Model architecture | On-demand live spatial inference for any of 3,116 cells, predicted NAQI category, 6-class posterior distribution, predictor telemetry, ground truth validation if collocated | Restricted to 2023 calendar dates for which collocated satellite and reanalysis predictors are processed. |
| **7** | `📈 CPCB Next-Day Station Forecast` | Lines 1450–1749 | `data/.../ground_station_targets_daily.parquet`, `data/.../master_analytical_panel_2023.parquet` | **CPCB Operational Forecaster** (`cpcb_next_day_operational_forecaster.joblib`, `v2.0`), Retrospective Oracle | Station selector (38 stations), Forecast Origin Date ($t$), Evaluation Mode (Operational vs Oracle) | 1-day ahead numeric continuous AQI forecast, predicted NAQI category, calibrated 80% & 95% prediction intervals, persistence benchmark comparison, historical 14-day trajectory | Causal origin $t$; target variable is CAAQMS 24-hr mean continuous AQI, not the 4 PM Daily Bulletin. |

---

## 6. Audit & Verification Sign-Off

- **Production Integrity:** Option A Spatial Classifier (`optionA_thresh_shift_et_full_model.joblib`) and CPCB Operational Forecaster (`cpcb_next_day_operational_forecaster.joblib`) are verified as the active models.
- **Research Isolation:** Multi-Year Hybrid `v3.0` and Dual-Head `v3.1 C9` are confirmed as research-only artifacts not loaded by production services.
- **Reproducibility:** All artifact hashes are verified. All 219 tests pass without failure.
