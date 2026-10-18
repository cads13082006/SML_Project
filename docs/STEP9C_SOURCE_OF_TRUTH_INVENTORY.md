# STEP 9C: SOURCE OF TRUTH INVENTORY & CANONICAL REPOSITORY RECORD

**Project:** Spatio-Temporal Air Quality Pattern Classifier & Next-Day CPCB Forecaster  
**Geographic Domain:** National Capital Territory (NCT) of Delhi, India  
**Auditor:** Scientific Assistant (DeepMind Antigravity)  
**Date of Audit:** November 18, 2026  
**Status:** **AUTHORITATIVE RECONCILED RECORD (READ-ONLY BASELINE FOR FINAL PPT & THESIS REPORT)**

---

## 1. Project Identity, Problem Statement & Academic Objectives

### A. Formal Project Title
**Urban Air Quality Pattern Classifier & Next-Day Station Forecaster:** A Multi-Modal Machine Learning System Integrating Satellite Column Observations, Atmospheric Reanalysis, and In-Situ Ground Metrology Across the National Capital Territory of Delhi.

### B. Problem Statement: The 98.81% Urban Monitoring Void
1. **The Spatial Dimension:**
   - The National Capital Territory (NCT) of Delhi spans an administrative area of approximately **$1,483\text{ km}^2$**.
   - Under standard sinusoidal projection ($1\text{ km}$ nominal resolution), Delhi NCT and its $5\text{ km}$ National Capital Region (NCR) buffer comprise **3,116 contiguous grid cells**.
   - However, continuous regulatory air quality monitoring is physically restricted to just **37 occupied grid cells** (housing 38 physical CPCB/DPCC monitoring stations, with Pusa collocated).
   - Consequently, **3,079 grid cells — 98.81% of Delhi's territory — have zero direct physical ground monitoring infrastructure**.
   - Traditional geospatial interpolation heuristics (e.g. Inverse Distance Weighting - IDW, Ordinary Kriging) fail across urban environments because they assume isotropic spatial smoothness, over-predict the majority class (Moderate/Poor), and fail to capture extreme localized pollution boundaries caused by surface topography and micro-meteorological stagnation.
2. **The Temporal Dimension:**
   - Air quality management authorities (e.g. Commission for Air Quality Management - CAQM) enforce emergency curtailment measures (Graded Response Action Plan - GRAP Stages I through IV) based on 24-to-48 hour advance forecasts.
   - Existing physical chemical transport models (e.g. WRF-Chem, GEOS-Chem) require massive high-performance computing clusters and dynamic real-time emissions inventories that are rarely updated in developing megacities.
   - An operational statistical machine learning forecaster must generate an early-morning continuous and categorical AQI prediction for the target calendar day (00:00:00 to 23:59:59 IST) issued at approximately 00:30 IST using strictly causal historical telemetry (\le t), eliminating look-ahead data leakage.

### C. Core Project Objectives
1. **Spatial Classification Objective (Module 1):** Develop, validate, and deploy a supervised spatio-temporal classifier to classify daily air pollution patterns into the 6 statutory Central Pollution Control Board (CPCB) National Air Quality Index (NAQI) categories across all 3,116 grid cells with spatial generalizability across unmonitored enclaves.
2. **Temporal Forecasting Objective (Module 2):** Develop, validate, and deploy a strictly causal early-morning target-day continuous numeric AQI regressor and categorical forecaster (issued at ~00:30 IST) for all 38 physical CPCB/DPCC monitoring stations in Delhi NCT, equipped with empirically calibrated uncertainty intervals.
3. **Public Health Safety Prioritization:** Address the public health asymmetry of air pollution: false negatives in the Severe category ($AQI > 400$) carry severe public health consequences. Implement cost-sensitive and decision-threshold optimization to maximize Severe category recall while preserving overall accuracy.
4. **Interactive Environmental Intelligence Platform:** Deploy a unified, multi-page interactive web application (`app/streamlit_app.py`) providing high-throughput map rendering, diagnostic on-demand spatial inference, station-level forecasting, and complete scientific telemetry.


### D. Repository & Git State Confirmation
- **Historical Git History:** Preserves **7 historical Git commits** on branch main (HEAD commit SHA db073a7d4b02e157530d620252ef9f1a03050cce).
- **Audit & Review Phase Status:** During the verification, defect reconciliation, UI polish, and academic deliverables phases (Steps 9A, 9B, and 9C), **strictly zero new Git commits and zero Git pushes** have been performed (git status shows clean tracking with uncommitted working directory edits). Existing historical commits remain intact.

---

## 2. Multi-Modal Dataset Sources & Acquisition Inventory

The repository integrates 4 distinct multi-modal data streams across satellite remote sensing, global meteorological reanalysis, and federal ground metrology:

| Data Stream | Primary Source Agency | Sensor / Product Name | Native Spatial Resolution | Temporal Frequency | Measured Parameters / Features |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ground Metrology (Target $y$)** | CPCB / DPCC / IMD / IITM (India) | CAAQMS Regulatory Monitoring Stations | Point coordinates (38 physical stations inside Delhi NCT) | Continuous 15-min / Hourly aggregated to 24-hr daily mean | $\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3$, Continuous Station AQI, Official NAQI Category |
| **Satellite Aerosol Column** | NASA Earthdata / EOSDIS (USA) | MODIS MAIAC (MCD19A2 Version 6.1, Terra & Aqua) | $1\text{ km} \times 1\text{ km}$ Sinusoidal Grid (Tile h24v05) | Daily daytime overpasses (~10:30 & ~13:30 local solar time) | Aerosol Optical Depth (AOD at 0.47 µm & 0.55 µm), Ångström Exponent (470/550 nm), AOD QA flags, cloud masks |
| **Satellite Trace Gas Column** | ESA Copernicus / Sentinel-5P (Europe) | TROPOMI (Level-2 Offline / RPRO NO₂) | $5.5\text{ km} \times 3.5\text{ km}$ at nadir | Daily early-afternoon overpass (~13:30 local solar time) | Tropospheric $\text{NO}_2$ column density ($\text{mol}/\text{m}^2$), slant column, surface albedo, quality assurance flag ($qa\_value \ge 0.50$) |
| **Atmospheric Reanalysis** | NASA GMAO (USA) | MERRA-2 (M2T1NXFLX, M2T1NXSLV, M2T1NXAER) | $0.5^\circ \times 0.625^\circ$ ($\sim 50\text{ km} \times 60\text{ km}$) | 1-hourly / 3-hourly aggregated to overpass window & daily mean | Boundary Layer Height (PBLH), Temperature at 2m ($T_{2m}$), Surface Wind Vectors ($u_{10m}, v_{10m}$), Wind Speed, Ventilation Index, Surface Pressure, Specific Humidity |

### Spatial & Temporal Dimensions
1. **Master Sinusoidal Spatial Grid:**
   - **Total Grid Cells:** Exactly **3,116 cells**.
   - **Classification:** 1,567 Interior NCT + 330 Boundary NCT (Total 1,897 NCT-intersecting) + 1,219 Buffer NCR cells.
   - **Cell Dimension:** Nominal $1\text{ km} \times 1\text{ km}$ sinusoidal projection (MODIS tile grid definition).
   - **Geographic Extent:** Latitude $[28.4042^\circ\text{N}, 28.8792^\circ\text{N}]$, Longitude $[76.8403^\circ\text{E}, 77.3500^\circ\text{E}]$.
   - **Grid Row/Col Range:** `sin_row` $\in [134, 191]$, `sin_col` $\in [874, 964]$.
2. **Ground Truth Collocation:**
   - Exactly **38 physical CPCB/DPCC monitoring stations** occupy **37 unique grid cells** (Pusa DPCC and Pusa IMD are collocated within cell `DELHI_SIN_R0163_C0925`).
3. **Temporal Span:**
   - **Primary Evaluated Year:** 365 days (January 1, 2023 to December 31, 2023).
   - **Total Inferences Generated:** $3,116\text{ cells} \times 365\text{ days} = \mathbf{1,137,340}\text{ grid-day inferences}$.
   - **Multi-Year Ground Metrology Archive:**
     - 2018–2021 Panel: $N = 43,607$ station-days across 38 stations (Used for multi-year research modeling).
     - 2022 Held-Out Benchmark: $N = 11,219$ station-days (Preserved independent evaluation test set).
     - 2023 Full-Year Panel: $N = 12,203$ matched station-day pairs ($N = 11,822$ lag-complete forecaster pairs).

---

## 3. Production Models vs. Research Candidates Registry

To eliminate ambiguity in academic presentations and theses, the status of every model artifact in the repository is strictly classified:

### A. Production Champions (Active in Dashboard UI)
1. **Spatial Classifier Champion (Module 1):**
   - **Artifact File:** `outputs/models/artifacts/optionA_thresh_shift_et_full_model.joblib` (SHA256: `436bd7df...`, Size: 74.17 MB).
   - **Metadata:** `outputs/models/optionA_production_metadata.json`.
   - **Architecture:** ExtraTreesClassifier ($n=200$, `min_samples_split=2`, `class_weight='balanced'`) with Decision Threshold Shift on the Severe class ($\tau_{\text{severe}} = 0.30$).
   - **Input Features:** Complete 46 canonical features (spatial topography, cyclic calendar harmonics, MERRA-2 meteorology, MODIS AOD, Sentinel-5P $\text{NO}_2$, and instrument missingness masks).
   - **Status:** **ACTIVE PRODUCTION CHAMPION** (Serves live on-demand inference on Dashboard Page 6).
   - **Performance:** **69.01% Overall Accuracy**, **59.34% Balanced Accuracy**, **0.6017 Macro F1**, **83.70% Severe Recall**.
2. **CPCB Next-Day Forecaster Champion (Module 2):**
   - **Artifact File:** `outputs/models/artifacts/cpcb_next_day_operational_forecaster.joblib` (SHA256: `c1f63e98...`, Size: 0.11 MB).
   - **Metadata:** `outputs/models/cpcb_forecaster_operational_metadata.json`.
   - **Architecture:** Strictly Causal `HistGradientBoostingRegressor` (Version `v2.0-strictly-causal-histgb`).
   - **Input Features:** 24 predictors restricted to date index $\le t$ (7 in-situ ground telemetry features, 8 deterministic calendar/spatial features, and 9 NASA MERRA-2 daily mean reanalysis variables & backward differences).
   - **Operational Latency Qualification:** While mathematically causal on historical panels (zero +1$ prognostic variables), 9 of the 24 features (37.5%) originate from NASA MERRA-2 reanalysis, which has an empirical publication latency of 2 to 3 weeks. Thus, at 00:30 IST on day +1$, real-world deployment requires either operational NWP forecast substitution or fallback to in-situ-only features (such as research model v3.0).
   - **Status:** **ACTIVE PRODUCTION CHAMPION** (Serves live station forecasts on Dashboard Page 7).
   - **Performance:** **MAE 38.91**, **RMSE 53.23**, **$R^2$ 0.3727**, **Categorical Accuracy 63.44%**, **Balanced Accuracy 54.36%**, **Severe Recall 55.57%**.
   - **Prediction Intervals:** Independently calibrated on October 2023 validation residuals ($\pm 52.9$ for nominal 80%, $\pm 71.8$ for nominal 90%) yielding **74.78%** and **88.10%** test coverage during winter holdout.

### B. Preserved Baseline & Benchmark Models
1. **Random Forest Spatial Baseline (CP4):**
   - **Artifact:** `outputs/models/artifacts/rf_full_model.joblib`.
   - **Status:** Preserved Baseline (Served on Page 2 for precomputed benchmark slices; selectable on Page 6).
   - **Performance:** 65.47% Accuracy, 53.30% Balanced Accuracy, 78.50% Severe Recall.
2. **HistGradientBoosting Spatial Baseline (CP4):**
   - **Artifact:** `outputs/models/artifacts/hgb_full_model.joblib`.
   - **Status:** Preserved Baseline (Served on Page 2 and Page 6).
   - **Performance:** 65.33% Accuracy, 53.07% Balanced Accuracy, 78.38% Severe Recall.
3. **Retrospective CPCB Oracle Forecaster:**
   - **Artifact:** `outputs/models/artifacts/retrospective_cpcb_oracle_forecaster.joblib`.
   - **Status:** Academic Benchmark Only (Selectable on Page 7 via radio toggle to demonstrate a retrospective benchmark with lookahead next-day reanalysis meteorology; designated as Retrospective Oracle Benchmark, not a mathematical upper bound).
   - **Performance:** MAE 37.12, RMSE 51.48, $R^2$ 0.4132, Severe Recall 44.74%.
4. **Persistence Forecaster Benchmark:**
   - **Formula:** $\widehat{AQI}_{t+1} \equiv AQI_t$ (Yesterday's 24-hr mean repeated).
   - **Status:** Traditional Zero-Cost Baseline (Displayed on Page 7).
   - **Performance:** MAE 39.94, RMSE 56.39, $R^2$ 0.2962, Severe Recall 65.94%.

### C. Strictly Isolated Research Candidates (NOT in Production)
1. **Multi-Year Hybrid Forecaster (v3.0):**
   - **Artifact:** `outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib`.
   - **Status:** **RESEARCH ONLY**. Trained across 2018–2021 data. Evaluated on 2022 held-out test set (MAE 35.36 vs Persistence 37.75) and 2023 (MAE 35.15 vs Persistence 38.46).
2. **Dual-Head Multi-Year Candidate C9 (v3.1):**
   - **Artifact:** `outputs/models/step7a_head2_champion_c9.joblib`.
   - **Status:** **RESEARCH ONLY**. Dual-Head combining numeric regression with direct cost-sensitive ordinal classification. Evaluated on 2020–2021 validation (Accuracy 62.48% vs Persistence 62.00%) and 2022 held-out test (Accuracy 62.88% vs Persistence 63.67%). Frozen as research candidate per user directive.

---

## 4. The 46 Canonical Spatial Predictor Features Catalog

All 46 features were frozen at Checkpoint 3-G and are loaded dynamically via `src/models/model_protocol.py`:

```
1.  sinu_x_m                         - Sinusoidal projected X coordinate (meters)
2.  sinu_y_m                         - Sinusoidal projected Y coordinate (meters)
3.  centroid_lat                     - Geographic latitude of cell centroid (degrees N)
4.  centroid_lon                     - Geographic longitude of cell centroid (degrees E)
5.  dist_to_delhi_centroid_km        - Euclidean distance to Connaught Place centroid (km)
6.  nct_overlap_fraction             - Spatial intersection fraction with official Delhi NCT polygon
7.  sin_doy                          - Harmonic sine of Day of Year (Annual seasonality)
8.  cos_doy                          - Harmonic cosine of Day of Year (Annual seasonality)
9.  sin_month                        - Harmonic sine of calendar month
10. cos_month                        - Harmonic cosine of calendar month
11. sin_dow                          - Harmonic sine of Day of Week (Weekly cycle)
12. cos_dow                          - Harmonic cosine of Day of Week (Weekly cycle)
13. is_weekend                       - Binary indicator for weekend anthropogenic reduction (Sat/Sun)
14. season_Winter                    - One-hot binary indicator: Dec 1 to Feb 15
15. season_Pre_Monsoon               - One-hot binary indicator: Feb 16 to Jun 15
16. season_Monsoon                   - One-hot binary indicator: Jun 16 to Sep 30
17. merra2_pblh_overpass             - Planetary Boundary Layer Height at satellite overpass (meters)
18. merra2_t2m_overpass              - Surface air temperature at 2 meters at overpass (Kelvin)
19. merra2_u10m_overpass             - 10-meter zonal wind component at overpass (m/s)
20. merra2_v10m_overpass             - 10-meter meridional wind component at overpass (m/s)
21. merra2_wind_speed_overpass       - 10-meter scalar wind speed at overpass (m/s)
22. merra2_wind_direction_from_deg   - Meteorological wind direction from which wind blows (degrees)
23. merra2_wind_dir_sin              - Trigonometric sine of wind direction
24. merra2_wind_dir_cos              - Trigonometric cosine of wind direction
25. merra2_ventilation_index         - Atmospheric Ventilation Index: PBLH × Wind Speed (m²/s)
26. merra2_rh_overpass               - Relative humidity at 2 meters at overpass (%)
27. merra2_qv2m_overpass             - Specific humidity at 2 meters at overpass (kg/kg)
28. merra2_ps_overpass               - Surface atmospheric pressure at overpass (Pa)
29. merra2_pblh_daily_mean           - 24-hour calendar-day mean Planetary Boundary Layer Height (m)
30. merra2_t2m_daily_mean            - 24-hour calendar-day mean surface temperature (Kelvin)
31. merra2_wind_speed_daily_mean     - 24-hour calendar-day mean 10-meter wind speed (m/s)
32. modis_mean_aod_047               - MODIS MAIAC Aerosol Optical Depth at 470 nm (Blue band)
33. modis_mean_aod_055               - MODIS MAIAC Aerosol Optical Depth at 550 nm (Green band)
34. modis_angstrom_exponent_470_550  - Ångström Turbidity Exponent (Particle size proxy: -ln(AOD470/AOD550)/ln(470/550))
35. modis_valid_coverage_fraction    - Spatial fraction of cell covered by valid MAIAC retrieval pixels
36. modis_valid_passes_count         - Number of valid satellite overpass retrievals (Terra/Aqua, 0, 1, or 2)
37. s5p_area_weighted_no2_mol_m2     - Sentinel-5P TROPOMI tropospheric NO₂ column density (mol/m²)
38. s5p_valid_coverage_fraction      - Spatial fraction of cell covered by valid TROPOMI footprints
39. s5p_contributing_footprints_count- Number of TROPOMI sounding polygons intersecting the 1 km² cell
40. s5p_mean_qa                      - Area-weighted mean quality assurance flag of contributing TROPOMI pixels
41. is_observed_modis                - Binary flag: True if at least one valid MODIS AOD retrieval exists
42. modis_missing_cloud_screened     - Binary flag: True if MODIS missing due to convective cloud screening
43. modis_missing_no_swath           - Binary flag: True if cell fell in orbital swath gap between passes
44. is_observed_s5p                  - Binary flag: True if valid Sentinel-5P TROPOMI measurement exists
45. s5p_missing_cloud_screened       - Binary flag: True if TROPOMI missing due to cloud fraction > 0.50
46. s5p_missing_orbital_gap          - Binary flag: True if cell fell in orbital swath gap between orbits
```

---

## 5. Dashboard Seven Pages Architecture & Provenance

The production dashboard (`app/streamlit_app.py`) provides 7 distinct scientific views:

1. **Page 1: 🏛️ Overview & Study Design (`?page=overview`)**
   - Executive metrics summary (3,116 cells, 38 stations, 365 days, 1,137,340 inferences).
   - Multi-sensor satellite and reanalysis architecture diagram.
   - Statutory CPCB National Air Quality Index (NAQI) breakpoint reference table.
   - The 98.81% monitoring void problem statement.
2. **Page 2: 🗺️ Interactive Delhi Pollution Map (`?page=map`)**
   - High-throughput spatial visualization of precomputed Random Forest and HistGradientBoosting benchmark slices.
   - Seasonal presets (Jan 15 Winter, Apr 15 Dust, Jul 15 Monsoon, Nov 5 Smog) and monthly aggregates.
   - Sub-120 ms rendering latency via precomputed parquet slices (`delhi_grid_sample_dates.parquet`).
3. **Page 3: 📊 Model Performance & Benchmarks (`?page=benchmarks`)**
   - 5-Fold Station-Grouped Cross-Validation performance comparisons between Random Forest (65.47%) and HistGradientBoosting (65.33%).
   - Full $6 \times 6$ confusion matrices, precision/recall/F1 tables, and post-calibration reliability curves.
4. **Page 4: 🔍 Feature Attribution & Importance (`?page=features`)**
   - Random Forest Mean Decrease in Impurity (MDI) feature importance rankings.
   - Confirms PBLH (Overpass/Daily), Ventilation Index, DOY harmonics, MODIS AOD, and Sentinel-5P $\text{NO}_2$ as top 5 predictors.
   - Meteorological correlation heatmaps and partial dependence plots.
5. **Page 5: 📡 Ground Observations & Coverage (`?page=ground`)**
   - Complete directory of all 38 physical CPCB/DPCC monitoring stations with coordinates, zones, and hosting agencies.
   - Full-year 365-day data completeness heatmap for 2023.
   - Extreme event tracking table capturing November 2023 severe smog episodes.
6. **Page 6: 🔮 Interactive Grid Prediction (`?page=prediction`)**
   - On-demand live ML inference engine invoking Option A Production Champion ($\tau = 0.30$, 69.01% validated accuracy).
   - 14 geographically reconciled locality presets (8 CPCB collocated + 6 unmonitored civic spaces).
   - Completely un-conflated cards for Model Estimate vs Ground Sensor Observation vs Unmonitored Grid Cell.
   - Full 6-class posterior probability distribution with 30% severe trigger threshold line.
7. **Page 7: 📈 CPCB Next-Day Station Forecast (`?page=forecast`)**
   - Early-morning (~00:30 IST) target-day CAAQMS station-level continuous AQI regressor and NAQI category forecaster for the ensuing 24-hr daily mean.
   - Operational Causal mode (past data only) vs Retrospective Oracle mode (with tomorrow's MERRA-2 reanalysis).
   - 4-pillar KPI cards: Current Day (Day $t$), ML Forecast (Day $t+1$), Persistence Baseline, and Archived Ground Truth.
   - Calibrated empirical prediction intervals ($\pm 52.9$ for 80% nominal; $\pm 71.8$ for 90% nominal).
   - 7-day historical antecedent trend chart leading into the forecast.

---

## 6. Authoritative Scientific Literature & Bibliography

The methodology and system architecture are grounded in peer-reviewed scientific literature:

1. **National Air Quality Index (NAQI) Standard:**
   - Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Government of India. (2014). *National Air Quality Index: Report of the Technical Study Group*. New Delhi: CPCB.
2. **Spatial Cross-Validation & Spatial Autocorrelation:**
   - Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., ... & Dormann, C. F. (2017). Cross-validation strategies for compact spatio-temporal data: Spatial blocks, clustering, and buffering. *Ecography*, 40(8), 913–929.
3. **Satellite Aerosol Optical Depth (MODIS MAIAC):**
   - Lyapustin, A., Wang, Y., Korkin, S., & Huang, D. (2018). MODIS Collection 6 MAIAC algorithm. *Atmospheric Measurement Techniques*, 11(10), 5741–5765.
4. **Tropospheric Trace Gas Remote Sensing (Sentinel-5P TROPOMI):**
   - Veefkind, J. P., Aben, I., McMullan, K., Förster, H., de Vries, J., Otter, G., ... & Levelt, P. F. (2012). TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations of the atmospheric composition for climate, air quality and ozone layer applications. *Remote Sensing of Environment*, 120, 70–83.
5. **Atmospheric Reanalysis (NASA MERRA-2):**
   - Gelaro, R., McCarty, W., Suárez, M. J., Todling, R., Molod, A., Takacs, L., ... & Zhao, B. (2017). The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). *Journal of Climate*, 30(14), 5419–5454.
6. **Machine Learning for Surface Particulate Estimation:**
   - Di, Q., Kloog, I., Koutrakis, P., Lyapustin, A., Wang, Y., & Schwartz, J. (2016). Assessing PM2.5 concentrations with high spatiotemporal resolution using random forest over the contiguous United States. *Environmental Science & Technology*, 50(9), 4816–4824.
7. **Tree Ensembles & Gradient Boosting:**
   - Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
   - Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
   - Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., ... & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30, 3146–3154.

---

## 7. Explicit Disclosures & Scientific Caveats

In accordance with strict academic integrity:

1. **Nominal Spatial Resolution:** The grid cell is an **approximately $1\text{ km}$ spatial cell** ($1\text{ km} \times 1\text{ km}$ nominal sinusoidal projection), not an exact planar square kilometer due to ellipsoidal projection convergence.
2. **Unmonitored Prediction Basis:** Inferences in unmonitored locations are generated by passing the full **46-feature vector** (including spatial coordinates, distance to center, seasonal harmonics, and instrument missingness masks) through Option A ExtraTrees, not merely satellite and MERRA-2 alone.
3. **Data Horizon (No 2024–2025 Validation):** All ground metrology and satellite training data terminate strictly on **December 31, 2023**. Zero ground or satellite data exists in the repository for 2024–2025; no claims of 2024–2025 independent validation can be made.
4. **Prediction Intervals Interpretation:** The intervals ($\pm 52.9$ and $\pm 71.8$) are **empirical residual envelopes** calibrated on October 2023 residuals. Due to seasonal heteroscedasticity during winter inversion, actual winter holdout coverage is **74.78%** (80% nominal) and **88.10%** (90% nominal). They must never be described as guaranteed theoretical coverage intervals.
5. **Operational Forecaster Timing:** Predicts 24-hr calendar-day mean AQI (00:00:00 to 23:59:59 IST). Because telemetry aggregation completes after the 23:00 reading, the forecast is issued at **00:30 IST on the morning of day $t+1$** (an early-morning nowcast/forecast).
6. **Verification Level Disclosure:** Backend inference, mathematical schemas, and HTTP endpoints are 100% verified. Full automated browser DevTools clicks and pixel-level screenshot rendering were not performed programmatically due to headless environment constraints; interactive validation is fulfilled through manual localhost demonstration (Step 9D).
