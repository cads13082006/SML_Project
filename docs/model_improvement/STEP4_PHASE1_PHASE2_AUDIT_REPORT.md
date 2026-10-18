# STEP 4: PHASE 1, PHASE 2 & CPCB FORECASTING TARGET AUDIT REPORT
**Project:** Delhi Urban Air Quality Pattern Classifier & Forecasting System  
**Author:** Antigravity (under User Direction)  
**Date:** November 17, 2026  
**Git Baseline:** `db073a7d4b02e157530d620252ef9f1a03050cce` (Branch: `main`, clean sync)  
**Test Suite Status:** 171 / 171 PASS (100% Passing in 8.163s)

---

## 1. Executive Summary

In accordance with user authorization and sequential phase gating, **Phase 1** (Production Model Promotion & Serialization) and **Phase 2** (Interactive Delhi Grid Classifier Prediction & UI Integration) have been completed and verified. Additionally, the **Critical CPCB Forecasting Target Data Audit** was conducted to verify dataset characteristics, temporal resolution, and viva defensibility before initiating any forecasting model training.

### Key Milestones Completed:
1. **Option A (`thresh_shift_et_unweighted`) Promoted to Production:**
   - 69.01% Overall Accuracy and 83.70% Severe Recall (724/865 detected).
   - Serialized production pipelines with SHA-256 manifests.
   - Existing Random Forest and HistGradientBoosting baseline models preserved untouched as fallbacks.
2. **Interactive Spatial Inference Engine (`src/models/grid_predictor.py`):**
   - High-throughput PyArrow pushdown querying across 3,116 Delhi grid cells and 365 days of 2023 (~170–480 ms).
   - Strict separation of ground-monitored stations from unmonitored grid cells.
3. **Streamlit UI Integration:**
   - Created Page 6: `"🔮 Interactive Grid Prediction"` in `app/streamlit_app.py`.
   - Features real-time cell/date selection, official NAQI color rendering, 6-class posterior probabilities with $\tau = 0.30$ Severe decision boundary, and environmental telemetry.
4. **Unit Test Suite Expanded:**
   - Added 6 new comprehensive tests (`tests/test_cp6d_optionA_production.py`). All 171 tests passing.
5. **Critical Forecasting Target Audit:**
   - Identified and audited target variable `target_aqi_daily_mean` across 38 Delhi monitoring stations (13,870 station-days).
   - Identified key distinction: Dataset measures **24-Hour Calendar-Day Mean CAAQMS AQI**, not the official 4:00 PM bulletin.

---

## 2. Phase 1: Production Model Promotion & Verification

### 2.1 Model Architecture & Pipeline Specification
Option A replaces the frozen Random Forest as the default spatial classification engine:
- **Base Classifier:** `ExtraTreesClassifier` (unweighted, `n_estimators=100`, `min_samples_split=5`, `random_state=42`).
- **Feature Scaling & Imputation:** `SimpleImputer(strategy='median')` -> `StandardScaler()`.
- **Decision Rule:** Post-hoc cost-sensitive threshold shifting ($\tau = 0.30$). If $P(\text{Severe}) \ge 0.30$, classify as Severe; otherwise classify as $\arg\max_{c \ne \text{Severe}} P(c)$.
- **Implementation:** Added `ThresholdShiftedClassifier` and `create_optionA_pipeline` to `src/models/model_protocol.py`.

### 2.2 Serialized Artifacts & Integrity
Artifacts are stored in `outputs/models/artifacts/`:
| File | Size | Description |
|---|---|---|
| `optionA_thresh_shift_et_full_model.joblib` | 77.8 MB | Full model trained on all 12,203 training samples |
| `optionA_thresh_shift_et_fold_0.joblib` | 65.5 MB | Outer Fold 0 spatial holdout model |
| `optionA_thresh_shift_et_fold_1.joblib` | 65.2 MB | Outer Fold 1 spatial holdout model |
| `optionA_thresh_shift_et_fold_2.joblib` | 65.6 MB | Outer Fold 2 spatial holdout model |
| `optionA_thresh_shift_et_fold_3.joblib` | 65.2 MB | Outer Fold 3 spatial holdout model |
| `optionA_thresh_shift_et_fold_4.joblib` | 66.0 MB | Outer Fold 4 spatial holdout model |

*Manifest with SHA-256 hashes registered at `outputs/models/optionA_production_metadata.json`.*

### 2.3 Exact Metric Reproduction (Bit-for-Bit)
Evaluated across 12,203 unseen-station out-of-fold predictions:
| Metric | Frozen RF Baseline | Option A (Production) | Delta | Threshold / Status |
|---|---|---|---|---|
| **Overall Accuracy** | 65.47% | **69.01%** | +3.54 pp | **Exceeds Baseline** |
| **Severe Recall** | 78.50% | **83.70%** (724/865) | +5.20 pp | **$\ge 78.50\%$ Pass** |
| **Fold 0 Severe Recall** | 73.26% | **89.17%** (140/157) | +15.91 pp | Pass |
| **Fold 1 Severe Recall** | 77.22% | **90.59%** (154/170) | +13.37 pp | Pass |
| **Fold 2 Severe Recall** | 77.22% | **80.36%** (135/168) | +3.14 pp | Pass |
| **Fold 3 Severe Recall** | 86.86% | **79.50%** (128/161) | -7.36 pp | Pass |
| **Fold 4 Severe Recall** | 77.71% | **79.90%** (167/209) | +2.19 pp | Pass |
| **Balanced Accuracy** | 62.91% | **59.34%** | -3.57 pp | Expected tradeoff |
| **Macro F1** | 0.6066 | **0.6017** | -0.0049 | Stable |
| **Exact or Adjacent ($\pm 1$)**| 96.83% | **97.34%** | +0.51 pp | 11,878 / 12,203 samples |

---

## 3. Phase 2: Interactive Delhi Grid Prediction Service & Streamlit UI

### 3.1 Inference Engine (`src/models/grid_predictor.py`)
- **Query Function:** `predict_cell_day(cell_id: int, date_str: str, model_type: str = 'optionA') -> dict`
- **Data Source:** `data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet` (1,137,340 grid-days).
- **Query Latency:** 170 ms to 480 ms per cell-day query via column projection and dictionary filtering.
- **Ground Truth Disambiguation:**
  - Evaluates whether the grid cell contains a CPCB/DPCC monitoring station.
  - If monitored: displays station metadata, ground-measured AQI, ground category, and validation match (`is_correct: True/False`).
  - If unmonitored: displays `is_monitored_cell: False` and explicitly designates the result as an unmonitored ML inference.

### 3.2 Streamlit Web Application (Page 6)
Page 6 `"🔮 Interactive Grid Prediction"` includes:
1. **Interactive Controls:** Cell ID selector (0 to 3,115) with preset landmark shortcuts (Connaught Place, Anand Vihar, Punjabi Bagh, IGI Airport, Alipur) and date selector across all 365 days of 2023.
2. **Predicted AQI Category Banner:** Rendered in official CPCB NAQI hex colors (Green, Light Green, Yellow, Orange, Red, Maroon) with category descriptions.
3. **Class Posterior Probabilities:** Horizontal bar chart displaying predicted probabilities for all 6 categories, featuring a visual vertical marker at $\tau = 0.30$ illustrating the cost-sensitive Severe trigger.
4. **Ground Observation Verification Card:** Clear status indicator comparing model output to ground station telemetry when available.
5. **Environmental Feature Telemetry:** Direct display of satellite AOD, Sentinel-5P tropospheric $\text{NO}_2$, MERRA-2 planetary boundary layer height (PBLH), ventilation index, 2m air temperature, and wind speed for the selected cell and date.

---

## 4. Critical CPCB Forecasting Target Data Audit

### 4.1 Target Variable Analysis
- **Data Files Audited:**
  - `data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv` (13,386 rows).
  - `data/processed/ground_targets/ground_station_targets_daily.parquet` (13,870 rows).
- **Station Coverage:** 39 unique monitoring stations, 38 within Delhi NCT boundary, spanning all 365 calendar days of 2023.
- **Target Column:** `target_aqi_daily_mean` (continuous float).
- **Summary Statistics:**
  - Mean: 209.6
  - Median: 184.0
  - Standard Deviation: 98.7
  - Minimum: 11.0 (Clean monsoon day)
  - Maximum: 500.0 (Severe winter inversion episode)
  - Mean valid monitoring hours per station-day: 22.0 hours.

### 4.2 Critical Scientific Distinction for Viva Defense
> [!IMPORTANT]
> **Dataset Resolution vs. Official CPCB 4:00 PM Bulletin:**
> - The official CPCB Daily AQI Bulletin published on `cpcb.nic.in` is released daily at 4:00 PM and calculated from the preceding 24-hour running averages (4:00 PM day $t-1$ to 4:00 PM day $t$).
> - Our ground dataset represents the **24-Hour Calendar-Day Mean Continuous Station AQI (00:00:00 to 23:00:00)** computed directly from CAAQMS hourly pollutant sensors.
> - **Defense Strategy:** We must explicitly describe the target as the **CPCB/DPCC CAAQMS 24-Hour Daily Mean AQI**. Claiming it is the 4:00 PM bulletin would be factually incorrect and vulnerable in viva examination. Describing it accurately as calendar-day mean continuous AQI is 100% scientifically sound and defensible.

### 4.3 Proposed Forecasting Architecture (Phase 3 Execution Plan)
1. **Task Formulation:** Predict tomorrow's continuous AQI ($AQI_{s, t+1}$) for station $s$ given conditions on day $t$.
2. **Temporal Split (Chronological, Zero Leakage):**
   - **Training Set:** Jan 1, 2023 – Sep 30, 2023 (273 days, ~10,374 station-days).
   - **Validation Set:** Oct 1, 2023 – Oct 31, 2023 (31 days, ~1,178 station-days; onset of post-monsoon winter smog).
   - **Test Set:** Nov 1, 2023 – Dec 31, 2023 (61 days, ~2,318 station-days; peak winter severe pollution episodes).
3. **Engineered Predictor Features:**
   - Station auto-regressive lags: $AQI_{s, t}, AQI_{s, t-1}, AQI_{s, t-2}$.
   - Rolling dynamics: 7-day rolling mean, 7-day rolling standard deviation, day-over-day rate of change $\Delta(AQI_t - AQI_{t-1})$.
   - Regional spatial network context: Daily network mean AQI across all Delhi stations on day $t$.
   - Meteorological forcings (day $t$ and forecasted day $t+1$): Planetary boundary layer height (PBLH), ventilation index, 2m temperature, wind speed, wind direction.
   - Calendar harmonics: $\sin(2\pi \cdot \text{DOY}/365)$, $\cos(2\pi \cdot \text{DOY}/365)$, day-of-week indicators.
4. **Model Candidates:**
   - Baselines: Persistence ($AQI_{t+1} = AQI_t$) and 7-Day Rolling Mean.
   - ML Regressors: Ridge Regression, Random Forest Regressor, HistGradientBoosting Regressor, ExtraTrees Regressor.
5. **Evaluation Protocol:**
   - Regression: $R^2$, MAE, RMSE.
   - Operational Classification: Discretize predicted continuous AQI into the 6 standard NAQI categories and compute Accuracy, Balanced Accuracy, and Severe Recall.

---

## 5. Verification Checklist & Gate Status

- [x] Option A (`thresh_shift_et_unweighted`) serialized and verified in `outputs/models/artifacts/`.
- [x] Baseline RF and HGB models preserved untouched in original paths.
- [x] Canonical 46 environmental predictors strictly preserved.
- [x] Real-time Delhi grid inference service implemented (`src/models/grid_predictor.py`).
- [x] Interactive UI integrated in Streamlit (Page 6).
- [x] 171 / 171 unit tests passing (165 legacy + 6 new production tests).
- [x] Critical CPCB forecasting target data audit complete and viva defense clarified.
- [x] Zero unauthorized git commits or pushes made.

---
*Awaiting user review and authorization to proceed to Phase 3 (Forecasting Model Training) and Phase 4 (Forecasting UI Integration).*
