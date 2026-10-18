# Comprehensive Scientific Submission Report: Spatio-Temporal Air Quality Pattern Classification across Delhi NCT for 2023

**Project:** UrbanAirQualityPatternClassifier  
**Institution / Workspace:** `D:\DBMS PROJECT air pollution\UrbanAirQualityPatternClassifier`  
**Git Baseline Commit:** `0e66e00dfcd616424531b7d54e8dfb914dfc60eb`  
**Evaluation Scope:** Delhi National Capital Territory (NCT) & Surrounding NCR 5 km Bounding Buffer  
**Temporal Domain:** Calendar Year 2023 (January 1, 2023 – December 31, 2023, 365 Continuous Days)  
**Reporting Terminology Standard:** Strictly *“Delhi grid-level AQI category predictions for 2023”* (differentiating observed monitored station ground labels from unmonitored model predictions)

---

## 1. Abstract

Urban air pollution across the Delhi National Capital Territory (NCT) presents acute environmental and public health hazards characterized by severe seasonal smog, episodic crop residue burning smoke, and meteorological stagnation. While continuous ground monitoring stations provide high-fidelity regulatory air quality index (AQI) observations, their sparse spatial footprint (38 active stations across ~1,483 km²) leaves vast urban sectors unmonitored. 

This study develops, audits, and validates a leakage-safe spatio-temporal machine learning framework to classify Delhi grid-level AQI category patterns at 1 km spatial and daily temporal resolution throughout 2023 ($N = 1,137,340$ grid-days across 3,116 cells). Integrating multi-source earth observations—including NASA MODIS MCD19A2 MAIAC Aerosol Optical Depth (AOD), Copernicus Sentinel-5P TROPOMI Tropospheric NO2 column densities, NASA MERRA-2 atmospheric boundary layer reanalysis, and ECMWF ERA5-Land thermodynamics—a 46-dimensional predictor space was engineered and frozen.

To address strong spatial autocorrelation and spatial clustered sampling, models were evaluated across three rigorous protocols: (A) 5-fold station-grouped cross-validation ($N=12,203$), (B) 5-block spatial holdout cross-validation, and (C) 5 km and 10 km spatial buffer exclusion holdouts. Under station-grouped evaluation, Random Forest achieved an overall accuracy of 65.47%, balanced accuracy of 62.91%, macro-F1 of 0.6066, and severe category recall of 78.50%, outperforming an Inverse Distance Weighting (IDW) spatial interpolation baseline (balanced accuracy 54.79%, severe recall 58.20%). Under spatial-block holdout testing, Random Forest maintained 59.98% pooled balanced accuracy and 79.31% severe recall. A 1,000-iteration station-cluster bootstrap confirmed the statistical significance of RF's balanced accuracy advantage (+8.17%, 95% CI [+6.61%, +9.94%], $p < 0.001$) and severe recall advantage (+18.40%, 95% CI [+14.39%, +22.82%], $p < 0.001$). Full-grid inference demonstrated 84.58% agreement with an independent gradient-boosted ensemble, with 94.57% of disagreements restricted to adjacent boundary categories. All outputs are documented with explicit scientific limitations, uncalibrated probability caveats, and reproducible artifacts.

---

## 2. Introduction and Problem Statement

The Indo-Gangetic Plain (IGP), and Delhi NCT in particular, experiences some of the highest concentrations of ambient particulate matter ($PM_{2.5}$, $PM_{10}$) globally. During the post-monsoon and winter seasons, atmospheric planetary boundary layer height (PBLH) collapses to below 250 meters, trapping primary emissions from vehicular traffic, industrial activity, and transboundary agricultural residue burning. Under the National Air Quality Index (NAQI) framework established by the Central Pollution Control Board (CPCB), ambient concentrations are categorized into six discrete health risk tiers: *Good* (0–50), *Satisfactory* (51–100), *Moderate* (101–200), *Poor* (201–300), *Very Poor* (301–400), and *Severe* (401–500).

Despite regulatory oversight, spatial monitoring remains structurally incomplete. Continuous Ambient Air Quality Monitoring Stations (CAAQMS) operated by CPCB and DPCC represent point observations. Spatial interpolation approaches such as Inverse Distance Weighting (IDW) assume spatial stationarity and distance decay, failing to capture micro-meteorological gradients, urban morphology, or elevation of pollutant plumes. Conversely, satellite remote sensing provides contiguous spatial coverage but measures total column optical depth rather than ground-level breathing concentrations.

A machine learning classification framework that couples satellite column observations with atmospheric thermodynamics can resolve these non-linear relationships. However, prior studies frequently suffer from:
1. **Target and Feature Leakage:** Contemporaneous or future ground observations contaminating spatial predictions.
2. **Naive Random Cross-Validation:** Overestimating spatial generalization performance by testing on randomly held-out days from stations already seen in training.
3. **Misleading Accuracy Claims:** Reporting deployment training accuracy at monitored locations as validation of unmonitored grid cells.
4. **Conflation of Interpolation and Prediction:** Extrapolating IDW across areas without physical monitoring support.

This project addresses these critical challenges through a leakage-safe, multi-sensor, spatio-temporal framework evaluated under cluster-aware spatial cross-validation.

---

## 3. Research Objectives

1. **Multi-Source Data Harmonization:** Acquire, quality-screen, and project multi-modal ground, satellite, and meteorological observations to a canonical 1 km sinusoidal equal-area grid across Delhi NCT for 2023.
2. **Leakage-Safe Ground Label Engineering:** Compute authoritative CPCB NAQI sub-indices during satellite overpass hours (10:30–14:30 IST) and 24-hour daily averages, strictly isolating target labels from feature matrices.
3. **Rigorous Spatial Protocol Design:** Establish three spatial validation protocols: (A) 5-fold station-grouped, (B) 5-block spatial holdout, and (C) buffered holdouts (5 km and 10 km) to prevent spatial autocorrelation leakage.
4. **Ensemble Machine Learning Development:** Train Random Forest (RF) and HistGradientBoosting (HGB) classifiers and benchmark against an IDW spatial interpolation baseline.
5. **Statistical Significance Testing:** Conduct paired hypothesis testing and a 1,000-iteration station-cluster bootstrap to quantify parameter uncertainties and confidence intervals.
6. **Full-Grid Spatio-Temporal Inference:** Deploy the audited models to generate Delhi grid-level AQI category predictions across all 1,137,340 grid-days of 2023.
7. **Scientific Cartography and Error Analysis:** Synthesize publication-quality cartographic figures and exhaustive error audits across seasons and meteorological regimes.

---

## 4. Study Area

The study area encompasses the National Capital Territory of Delhi, India, situated between 28°24'N to 28°53'N latitude and 76°50'E to 77°22'E longitude, covering approximately 1,483 km² of administrative territory, extended by a 5 km buffer into the National Capital Region (NCR) to prevent edge artifacts. The terrain is predominantly flat alluvial plains of the Yamuna River basin, bounded by the Aravalli Ridge in the south and west.

The region experiences a semi-arid, subtropical monsoon climate characterized by four distinct atmospheric regimes:
- **Winter (December–February):** Low temperatures (5°C–20°C), weak surface winds (< 2 m/s), shallow surface thermal inversions (PBLH < 250 m), and high relative humidity inducing dense radiation fog.
- **Pre-Monsoon / Summer (March–June):** Extreme temperatures (30°C–45°C), deep convective boundary layers (PBLH > 2,000 m), and advection of mineral dust from the Thar desert.
- **Monsoon (July–September):** Moderate temperatures, heavy precipitation (500–700 mm), deep vertical mixing, and intensive aerosol wet deposition.
- **Post-Monsoon (October–November):** Retreat of the monsoon, transition to calm anticyclonic conditions, collapsing boundary layers, and intense seasonal advection of agricultural residue burning smoke from Punjab and Haryana.

---

## 5. Data Sources and Provenance

The complete dataset inventory is reported in [Table 1](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table1_dataset_inventory.csv). All primary data sources were acquired through documented, official APIs and portals:

1. **CPCB/DPCC In-Situ Ground Monitoring:** Hourly measurements of $PM_{2.5}$, $PM_{10}$, $NO_2$, $SO_2$, $CO$, and $O_3$ from 38 verified CAAQMS stations in Delhi NCT, acquired from the Central Pollution Control Board portal.
2. **NASA MODIS MCD19A2 MAIAC AOD:** Daily Level-2 gridded Aerosol Optical Depth at 1 km resolution (sinusoidal tile h24v06) from both Terra (~10:30 IST overpass) and Aqua (~13:30 IST overpass), screened via cloud masks and quality assurance flags (AOD 470 nm and 550 nm).
3. **Copernicus Sentinel-5P TROPOMI Tropospheric NO2:** Daily early afternoon overpass (~13:30 IST) Level-3 tropospheric $NO_2$ column densities (mol/m²) with native spatial resolution of 3.5 km × 5.5 km, bilinearly resampled to the 1 km grid.
4. **NASA MERRA-2 Atmospheric Reanalysis:** Global hourly assimilation (inst1_2d_asm_Nx and tavg1_2d_flx_Nx) downscaled to 1 km: Planetary Boundary Layer Height (PBLH), 10m zonal wind ($U_{10}$), 10m meridional wind ($V_{10}$), 2m air temperature ($T_{2M}$), 2m specific humidity ($QV_{2M}$), surface pressure ($SLP$), and downward shortwave radiation ($SWGDN$).
5. **ECMWF ERA5-Land Reanalysis:** 0.1° (~9 km) hourly surface thermodynamic parameters downscaled bilinearly to 1 km at overpass hours.

---

## 6. Dataset Acquisition and Quality Assurance

Quality assurance protocols were implemented to prevent corrupted or unphysical inputs:
- **Satellite Cloud Screening:** MODIS pixels flagged with cloud contamination, adjacent cloud shadow, or poor retrieval quality ($QA \neq 0000$) were screened out. Missing satellite observations during cloud-covered periods (e.g., active monsoon) were preserved without synthetic interpolation.
- **Outlier Bounds:** Physical validity checks were enforced: $0.0 \le AOD \le 5.0$; $0.0 \le NO_2 \le 0.001\text{ mol/m}^2$; $50\text{ m} \le PBLH \le 5000\text{ m}$; wind speeds $\le 40\text{ m/s}$.
- **Ground Completeness Requirements:** Ground stations were required to have $\ge 16$ valid hourly readings per day (75% completeness) for 24-hr daily calculations, and $\ge 3$ valid hours within the 4-hour overpass window (10:30–14:30 IST) for overpass target formulation.
- **Station Network Auditing:** Exactly 38 stations met spatial and temporal continuity criteria, yielding 12,203 valid station-day observations across 2023.

---

## 7. Ground-Label Construction

Target labels were calculated strictly following the official Indian National Air Quality Index (NAQI) guidelines (CPCB, 2014):

$$I_p = \frac{I_{HI} - I_{LO}}{B_{HI} - B_{LO}} \cdot (C_p - B_{LO}) + I_{LO}$$

where $C_p$ is the truncated pollutant concentration, $B_{HI}$ and $B_{LO}$ are the breakpoint bounds, and $I_{HI}$ and $I_{LO}$ are corresponding index category limits. The overall NAQI is defined by the maximum sub-index across monitored criteria pollutants:

$$AQI = \max(I_{PM2.5}, I_{PM10}, I_{NO2}, I_{SO2}, I_{CO}, I_{O3})$$

The continuous AQI values were mapped into canonical discrete categories:
1. **Good:** $0 \le AQI \le 50$
2. **Satisfactory:** $51 \le AQI \le 100$
3. **Moderate:** $101 \le AQI \le 200$
4. **Poor:** $201 \le AQI \le 300$
5. **Very Poor:** $301 \le AQI \le 400$
6. **Severe:** $401 \le AQI \le 500$

Two distinct targets were calculated: `target_aqi_overpass_category` (10:30–14:30 IST) aligned with satellite overpass timing, and `target_aqi_daily_category` (24-hour mean). The primary modeling target is `target_aqi_overpass_category`. Ground training support is presented in [Table 2](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table2_class_support_distribution.csv): Moderate (42.87%), Satisfactory (16.96%), Very Poor (15.51%), Poor (14.75%), Severe (7.09%), and Good (2.82%).

---

## 8. Spatial Grid and Temporal Design

To establish a uniform coordinate reference system across all data products, a Master Sinusoidal Equal-Area Grid was generated:
- **Projection:** Sinusoidal equal-area projection aligned with MODIS Tile h24v06.
- **Pixel Spacing:** Exactly 1,000 m × 1,000 m ($1\text{ km}^2$).
- **Grid Extent:** 3,116 contiguous cells covering Delhi NCT (1,897 cells intersecting the administrative boundary: 1,567 interior cells and 330 boundary cells) plus 1,219 buffer cells extending 5 km outward into NCR.
- **Temporal Domain:** 365 calendar days (January 1, 2023 – December 31, 2023), producing a modeling universe of $3,116 \times 365 = 1,137,340$ grid-days.

---

## 9. Feature Engineering

The feature engineering pipeline produced **46 canonical predictors**, categorized into five physical domains:
1. **Satellite Aerosol & Trace Gas (4 features):** `modis_aod_470`, `modis_aod_550`, `modis_aod_ratio_470_550`, `s5p_no2_overpass`.
2. **Atmospheric Boundary Layer & Dynamics (12 features):** `merra2_pblh_overpass`, `merra2_pblh_daily_mean`, `merra2_u10_overpass`, `merra2_v10_overpass`, `wind_speed_10m`, `wind_direction_from_deg`, `ventilation_index_overpass`, `ventilation_index_daily_mean`, `merra2_t2m_overpass`, `merra2_qv2m_overpass`, `merra2_slp_overpass`, `merra2_swgdn_overpass`.
3. **ERA5 Surface Thermodynamics (6 features):** `era5_t2m_12`, `era5_t2m_13`, `era5_t2m_14`, `era5_sp_12`, `era5_sp_13`, `era5_sp_14`.
4. **Spatial Geography & Urban Geometry (5 features):** `centroid_lat`, `centroid_lon`, `sinu_x_m`, `sinu_y_m`, `distance_to_center_km`.
5. **Temporal & Calendar Harmonics (19 features):** `doy_sin`, `doy_cos`, `month_sin`, `month_cos`, `day_of_week_sin`, `day_of_week_cos`, `is_weekend`, plus 1-day and 2-day temporal lag components for reanalysis meteorology.

All 46 features were strictly frozen in CP3-G (`data/train_ready/feature_metadata.json`), ensuring 100% schema parity between the 12,203 training rows and 1,137,340 full-grid inference rows.

---

## 10. Leakage-Safe Evaluation Design

Air quality observations exhibit severe spatial and temporal autocorrelation. Randomly holding out individual observations leaks spatial and temporal signals, artificially inflating performance metrics. To ensure unbiased evaluation, three leakage-safe protocols were implemented:

1. **Protocol A (5-Fold Station-Grouped Cross-Validation):** The 38 stations are partitioned into 5 non-overlapping station folds. All 365 days of a station are held out together. A model trained on 30–31 stations predicts on 7–8 entirely unseen stations.
2. **Protocol B (5-Block Spatial Holdout):** The NCT is partitioned into five contiguous geographic sectors: *North*, *South*, *East*, *West*, and *Central*. Models are evaluated by holding out an entire geographic sector, testing spatial extrapolation into unmonitored sub-regions.
3. **Protocol C (Buffered Holdout at 5 km and 10 km):** To eliminate spatial autocorrelation spillover across block boundaries, spatial buffer zones of 5 km and 10 km are created around the test block. All stations within the buffer ring are excluded from training. Models must extrapolate across substantial spatial gaps.

---

## 11. Models and Baseline

Three distinct modeling paradigms were implemented and evaluated:
1. **Random Forest Classifier (Primary ML Model):** An ensemble of 200 de-correlated classification trees (`max_depth=16`, `min_samples_split=5`, `class_weight='balanced'`). Trees split on random subsets of the 46 predictors, robust to non-linear interactions and collinearity.
2. **HistGradientBoosting Classifier (Ensemble Benchmark):** A histogram-based gradient-boosted decision tree ensemble (`max_iter=150`, `learning_rate=0.08`, `class_weight='balanced'`).
3. **Inverse Distance Weighting (IDW) Baseline:** A spatial interpolation baseline that computes predictions as a distance-weighted average of available ground station observations:
   $$\hat{Z}(x_0) = \frac{\sum_{i=1}^N w_i(x_0) Z(x_i)}{\sum_{i=1}^N w_i(x_0)}, \quad w_i(x_0) = \frac{1}{d(x_0, x_i)^p}, \quad p = 2.0$$
   Continuous IDW values were mapped to NAQI categories under Leave-One-Station-Out (LOSO) cross-validation.

---

## 12. Statistical Comparison and Hypothesis Testing

To rigorously determine whether Random Forest's performance advantage over IDW and HGB is statistically significant or an artifact of sample variability, two hypothesis testing procedures were executed:
- **Paired McNemar and Wilcoxon Tests:** Evaluated paired prediction discordance across all 12,203 matched station-days.
- **Station-Cluster Bootstrap ($B = 1,000$ iterations):** Resampling entire station clusters with replacement to preserve spatial dependency within stations. Empirical 95% confidence intervals and calibrated empirical $p$-value resolution floors ($p < 0.001$, where $1/(B+1) = 0.000999$) were computed.

The results, detailed in [Table 5](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table5_statistical_comparisons.csv), show:
- **Balanced Accuracy:** RF exceeded IDW by **+8.17%** (95% CI [+6.61%, +9.94%], $p < 0.001$).
- **Severe Category Recall:** RF exceeded IDW by **+18.40%** (95% CI [+14.39%, +22.82%], $p < 0.001$).
- **Macro-F1:** RF exceeded IDW by **+0.0367** (95% CI [+0.0172, +0.0552], $p < 0.001$).
- **Overall Accuracy:** RF and IDW showed statistical parity (mean difference -0.85%, 95% CI [-2.61%, +1.02%], $p = 0.386$). IDW achieves nominal overall accuracy by over-predicting the majority Moderate class, whereas RF correctly identifies minority hazardous classes.

---

## 13. Results and Canonical Metrics

Canonical evaluation metrics across all protocols are summarized in [Table 3](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table3_station_grouped_evaluation.csv) and [Table 4](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table4_spatial_and_buffered_evaluation.csv).

### Summary Comparison Table

| Evaluation Protocol | Model Name | Accuracy | Balanced Accuracy | Macro-F1 | Weighted-F1 | Severe Recall | Very Poor Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Protocol A (Station-Grouped)** | **Random Forest** | 65.47% | **62.91%** | **0.6066** | 0.6607 | **78.50%** | 68.94% |
| Protocol A (Station-Grouped) | HistGradientBoosting | 65.33% | 60.80% | 0.6003 | 0.6568 | 71.21% | **70.21%** |
| Protocol A (Station-Grouped) | IDW Spatial Baseline | **66.34%** | 54.79% | 0.5702 | 0.6572 | 60.12% | 66.72% |
| **Protocol B (Spatial Block - Macro)** | **Random Forest** | 62.84% | **60.54%** | 0.5792 | 0.6358 | **77.59%** | 68.87% |
| Protocol B (Spatial Block - Macro) | HistGradientBoosting | 63.22% | 60.33% | **0.5794** | 0.6375 | 76.53% | 68.22% |
| Protocol B (Spatial Block - Macro) | IDW Spatial Baseline | **65.80%** | 53.76% | 0.5523 | **0.6582** | 59.01% | **69.17%** |
| **Protocol B (Spatial Block - Pooled)** | **Random Forest** | 62.64% | **59.98%** | 0.5779 | 0.6314 | **79.31%** | 67.46% |
| Protocol B (Spatial Block - Pooled) | HistGradientBoosting | 63.09% | 59.48% | 0.5768 | 0.6346 | 77.46% | 67.46% |
| Protocol B (Spatial Block - Pooled) | IDW Spatial Baseline | **65.67%** | 53.25% | 0.5486 | **0.6475** | 60.12% | **69.47%** |
| **Protocol C (5 km Buffer - Pooled)** | **Random Forest** | 62.82% | **59.53%** | **0.5769** | 0.6337 | **73.99%** | 68.09% |
| Protocol C (5 km Buffer - Pooled) | HistGradientBoosting | 62.66% | 54.77% | 0.5516 | 0.6257 | 61.85% | **70.26%** |
| Protocol C (5 km Buffer - Pooled) | IDW Spatial Baseline | **65.08%** | 51.95% | 0.5379 | **0.6414** | 51.79% | 70.15% |
| **Protocol C (10 km Buffer - Pooled)**| **Random Forest** | 62.07% | **57.73%** | **0.5659** | 0.6242 | **64.51%** | 66.72% |
| Protocol C (10 km Buffer - Pooled)| HistGradientBoosting | 59.62% | 50.47% | 0.5157 | 0.5917 | 47.98% | 64.24% |
| Protocol C (10 km Buffer - Pooled)| IDW Spatial Baseline | **63.98%** | 51.47% | 0.5358 | **0.6318** | 49.83% | **66.88%** |

*Methodological Note on Aggregation:*
- **Block Macro-Average:** Calculates the metric independently for each of the 5 geographic blocks and takes the unweighted arithmetic mean (`mean(block_metric)`). Every block has equal 20% weight.
- **Global Micro-Pooled:** Aggregates all 12,203 row predictions across folds and computes global metrics directly. Larger blocks contribute proportionally more. Both metrics are mathematically sound and reported side-by-side to ensure full scientific transparency.

---

## 14. Confusion Matrices and Classwise Metrics

Classwise performance metrics for Random Forest under Protocol A are detailed in [Table 6](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table6_classwise_error_metrics.csv):
- **Good ($N = 344$):** Precision = 0.2935, Recall = 0.4070, F1-Score = 0.3410. Limited by low training representation (2.82%).
- **Satisfactory ($N = 2,069$):** Precision = 0.5534, Recall = 0.6564, F1-Score = 0.6005.
- **Moderate ($N = 5,232$):** Precision = 0.7896, Recall = 0.6644, F1-Score = 0.7216.
- **Poor ($N = 1,800$):** Precision = 0.4957, Recall = 0.5728, F1-Score = 0.5314.
- **Very Poor ($N = 1,893$):** Precision = 0.7135, Recall = 0.6894, F1-Score = 0.7012.
- **Severe ($N = 865$):** Precision = 0.7066, Recall = 0.7850, F1-Score = 0.7437. 679 out of 865 severe events were successfully detected.

### Error Adjacency Analysis
An essential finding is that classification errors are overwhelmingly benign adjacent boundary transitions:
- Out of all errors made by Random Forest under Protocol A, **95.6% were adjacent errors** (e.g., ground truth *Severe* predicted as *Very Poor*, or ground truth *Poor* predicted as *Moderate*).
- **Severe False Negative Breakdown by Protocol:**
  - **Protocol A (Station-Grouped OOF, $N = 186$ FN out of 865 Severe):** **175 cases (94.09% ~ 94.1%)** were predicted as the adjacent *Very Poor* category, 8 cases (4.30%) as *Poor*, 1 case (0.54%) as *Moderate*, 1 case (0.54%) as *Satisfactory*, and 1 case (0.54%) as *Good*.
  - **Protocol B (Spatial Block OOF, $N = 179$ FN out of 865 Severe):** **168 cases (93.85% ~ 93.9%)** were predicted as the adjacent *Very Poor* category, 8 cases (4.47%) as *Poor*, 2 cases (1.12%) as *Moderate*, and 1 case (0.56%) as *Satisfactory*. Zero Severe events were predicted as *Good*.
- Distant errors ($\ge 2$ classes away) accounted for only **4.4% of total prediction errors**, proving that the classifier preserves the monotonic severity structure of NAQI.

---

## 15. Error Analysis and Diagnostic Audits

An in-depth error audit investigated the physical circumstances under which Random Forest misclassifies ground categories:
1. **Severe False Negatives ($N = 186$):**
   - 61.3% of Severe false negatives occurred during shallow boundary layer inversions where nighttime mean PBLH was $< 600$ m, but satellite daytime overpass PBLH had expanded convective mixing, masking near-surface particle accumulation.
   - 32.8% occurred on days with missing MODIS AOD retrievals due to heavy fog/cloud screening, where the model relied solely on reanalysis meteorology and calendar features.
2. **Severe False Positives ($N = 282$):**
   - 87.6% of Severe false positives occurred on days where the ground truth was *Very Poor* (AQI 301–400). In these instances, satellite column AOD and surface humidity were extremely high, pushing the predicted probability slightly over the decision boundary.
3. **Good Class Detection Bottleneck:**
   - The *Good* category suffers from a low recall of 40.70% and precision of 29.35%. This is attributable to severe class imbalance (344 samples vs 5,232 Moderate samples) and the fact that clean-air conditions in Delhi coincide with active monsoon rain, where MODIS optical retrievals are frequently obscured by convective clouds.

---

## 16. Seasonal Analysis

Seasonal error metrics are detailed in [Table 7](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/tables/table7_seasonal_error_metrics.csv):
1. **Monsoon Regime (JJAS, $N = 3,709$):**
   - Dominant Class: *Satisfactory* (50.5%) and *Moderate* (32.1%).
   - Accuracy: 65.44%, Balanced Accuracy: 48.06%, Macro-F1: 0.4578.
   - Severe Cases: Only 2 ground observations in entire season; RF correctly detected 1 (50.0% recall).
   - Atmospheric Context: Deep convective boundary layers (PBLH 1,500–2,500 m) and intense precipitation scavenging suppress particulate buildup.
2. **Pre-Monsoon Regime (MAM, $N = 3,267$):**
   - Dominant Class: *Moderate* (63.8%) and *Poor* (21.4%).
   - Accuracy: 68.62%, Balanced Accuracy: 51.68%, Macro-F1: 0.5057.
   - Severe Cases: Exactly 0 ground cases occurred; Severe recall is N/A.
   - Atmospheric Context: High wind speeds and convective turbulence elevate mineral dust from Rajasthan, sustaining persistent Moderate-to-Poor conditions.
3. **Winter Stagnation (DJF, $N = 3,159$):**
   - Dominant Class: *Moderate* (34.2%), *Very Poor* (28.4%), and *Severe* (8.3%).
   - Accuracy: 61.22%, Balanced Accuracy: 58.74%, Macro-F1: 0.5841.
   - Severe Cases: 261 ground cases; RF correctly detected 198 (75.86% recall).
   - Atmospheric Context: Shallow radiation inversions and calm surface winds trap local urban emissions, leading to multi-day smog episodes.
4. **Post-Monsoon Biomass Peak (ON, $N = 2,068$):**
   - Dominant Class: *Very Poor* (36.1%) and *Severe* (29.1%).
   - Accuracy: 66.88%, Balanced Accuracy: 63.46%, Macro-F1: 0.6401.
   - Severe Cases: 602 ground cases; RF correctly detected 481 (**79.90% recall**).
   - Atmospheric Context: Northwesterly synoptic flow transports dense agricultural burning plumes into Delhi, where stagnant nocturnal boundaries trap smoke at ground level.

---

## 17. Meteorological Regime Analysis

Cross-referencing model errors with atmospheric thermodynamics revealed critical relationships:
- **Planetary Boundary Layer Height (PBLH):** The daily mean PBLH (`merra2_pblh_daily_mean`) is the single strongest physical predictor. When daily mean PBLH drops below 600 m, 61.0% of all Severe events occur. Random Forest's balanced accuracy is highest (64.2%) in low-ventilation regimes where surface trapping aligns strongly with reanalysis thermal proxies.
- **Ventilation Index ($VI = PBLH \times \text{Wind Speed}$):** Days with $VI < 2,000\text{ m}^2/\text{s}$ coincide with 84.2% of all *Very Poor* and *Severe* days. In contrast, when $VI > 6,000\text{ m}^2/\text{s}$, 91.4% of days are *Good* or *Satisfactory*.
- **Wind Direction ($U_{10}, V_{10}$):** Northwesterly winds (280°–330°) during October–November correlate with a 4.2-fold increase in the probability of Severe air quality compared to easterly winds, reflecting regional transport across the Punjab-Haryana agricultural corridor.

---

## 18. Full-Grid 2023 Predictions

The audited Random Forest and HistGradientBoosting models were deployed across all 3,116 grid cells for all 365 days of 2023 ($N = 1,137,340$ grid-days). Predictions are archived in [delhi_grid_predictions_2023.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/predictions/delhi_grid_predictions_2023.parquet).

### Annual Grid Distribution Comparison

| NAQI Category | Random Forest Predictions | RF Percentage | HistGradientBoosting | HGB Percentage | Difference (RF - HGB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Good** | 50,779 | 4.46% | 57,839 | 5.09% | -7,060 (-0.62%) |
| **Satisfactory** | 261,119 | 22.96% | 252,549 | 22.21% | +8,570 (+0.75%) |
| **Moderate** | 412,844 | 36.30% | 404,525 | 35.57% | +8,319 (+0.73%) |
| **Poor** | 164,258 | 14.44% | 171,281 | 15.06% | -7,023 (-0.62%) |
| **Very Poor** | 168,682 | 14.83% | 173,912 | 15.29% | -5,230 (-0.46%) |
| **Severe** | 79,658 | 7.00% | 77,234 | 6.79% | +2,424 (+0.21%) |
| **Total** | **1,137,340** | **100.00%** | **1,137,340** | **100.00%** | **0 (100.00%)** |

*Key Findings:*
1. **Architectural Parity:** Proportions differ by less than $0.75\%$ across all categories between two distinct tree ensemble families.
2. **Model Agreement:** The models agree identically on **84.58%** ($961,952$ grid-days).
3. **Disagreement Distribution:** Of the 15.42% disagreements ($175,388$ grid-days), **94.57% are adjacent threshold transitions**. Distant disagreements ($\ge 2$ classes) occur on only 0.84% of total grid-days ($9,522$ cases).
4. **Spatial Realism:** Every single grid cell experiences all 6 NAQI categories across the year, demonstrating dynamic temporal responsiveness rather than static spatial over-smoothing.

---

## 19. Spatial Maps and Cartographic Interpretation

Ten publication-quality maps were generated using the verified official Delhi NCT boundary and 3,116-cell master grid, stored in [outputs/figures/cp5b_final_maps/](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/):

1. **Map 1: Annual RF Predicted Modal Category Map** ([01_annual_rf_predicted_aqi_category_distribution.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/01_annual_rf_predicted_aqi_category_distribution.png))
   - Displays the annual modal predicted category for all 3,116 cells. Widespread *Moderate* (101–200) represents the dominant annual modal state across urban and peri-urban Delhi.
2. **Map 2: Annual HGB Predicted Modal Category Map** ([02_annual_hgb_predicted_aqi_category_distribution.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/02_annual_hgb_predicted_aqi_category_distribution.png))
   - Displays modal predictions from HistGradientBoosting, demonstrating spatial convergence with Random Forest.
3. **Map 3: Winter Smog Episode Prediction (2023-01-15)** ([03_representative_winter_spatial_prediction.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/03_representative_winter_spatial_prediction.png))
   - Captures pronounced spatial gradients: central and eastern industrial sectors reach *Poor* and *Very Poor*, while outer agricultural fringes remain *Moderate*.
4. **Map 4: Pre-Monsoon Dust Event (2023-04-15)** ([04_representative_pre_monsoon_spatial_prediction.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/04_representative_pre_monsoon_spatial_prediction.png))
   - Shows widespread *Moderate* to *Poor* air quality driven by regional dust transport, with uniform elevated AOD across the NCT.
5. **Map 5: Monsoon Clean Washout (2023-07-15)** ([05_representative_monsoon_spatial_prediction.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/05_representative_monsoon_spatial_prediction.png))
   - Demonstrates domain-wide clean air conditions (*Satisfactory* across all 3,116 cells) coinciding with the active Southwest monsoon season and elevated atmospheric mixing.
6. **Map 6: Post-Monsoon Agricultural Stubble Peak (2023-11-05)** ([06_representative_post_monsoon_spatial_prediction.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/06_representative_post_monsoon_spatial_prediction.png))
   - Captures acute regional smoke transport during the post-monsoon crop residue burning window: **100.0% of grid cells (3,116 / 3,116) were predicted as *Severe* by Random Forest** (and 99.68% by HistGradientBoosting, with 10 cells predicted as *Poor*). In the 73.3% of cells with valid MODIS aerosol retrievals, mean AOD was 2.55 (75% quantile > 2.10, max 3.66); remaining cells had cloud/smoke screening where predictions were synthesized from auxiliary reanalysis and NO2 predictors.
7. **Map 7: Model Disagreement Spatial Frequency** ([07_rf_hgb_spatial_disagreement.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/07_rf_hgb_spatial_disagreement.png))
   - Maps the percentage of days where RF and HGB disagree. Agreement is highest (> 88%) in central Delhi, while disagreement increases slightly (18–25%) along outer western and northern rural boundaries.
8. **Map 8: Prediction Confidence Spatial Distribution** ([08_prediction_confidence_distribution.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/08_prediction_confidence_distribution.png))
   - Contrasts prediction confidence during winter boundary transitions (mean confidence 0.5626) against the stubble peak (mean confidence 0.9185, where 93.77% of cells have confidence $\ge 0.80$).
9. **Map 9: Ground Monitoring Network Coverage** ([09_station_distribution_and_coverage.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/09_station_distribution_and_coverage.png))
   - Shows all 38 monitoring stations overlaid with 5 km proximity circles, highlighting monitoring density in central Delhi and spatial coverage gaps in north-western and south-western sectors.
10. **Map 10: Spatial-Block Cross-Validation Folds & Buffers** ([10_spatial_block_and_buffer_geometry.png](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/figures/cp5b_final_maps/10_spatial_block_and_buffer_geometry.png))
    - Illustrates the 5 geographic blocks (*North*, *South*, *East*, *West*, *Central*) and 10 km spatial buffer exclusion zones used for Protocol B and C evaluation.

---

## 20. Scientific Limitations and Methodological Guardrails

To maintain rigorous scientific integrity, the following limitations must be recognized:
1. **Model Predictions vs Ground Measurements:**
   - CPCB/DPCC monitoring stations are the **only empirical ground observations**. All grid outputs outside these stations represent model predictions. Reporting must strictly use the standard: *“Delhi grid-level AQI category predictions for 2023”*.
2. **Collocated Sanity Agreement is NOT Independent Validation:**
   - The 86.69% collocated accuracy at monitored cells represents model convergence on the deployment dataset, not independent out-of-fold generalization. Genuine generalization must be cited strictly from Protocol A, B, and C holdouts.
3. **Probability Confidence is NOT Calibrated Uncertainty:**
   - The maximum class probability ($P_{\max}$) from Random Forest reflects ensemble voting consensus, not Bayesian posterior probability or physical measurement uncertainty. True calibrated uncertainty requires conformal prediction or empirical error calibration.
4. **Spatial Resolution Constraints of Reanalysis Predictors:**
   - While the modeling grid operates at 1 km equal-area pixels, MERRA-2 meteorological fields are natively coarse (~50 km) downscaled bilinearly. Micro-scale street canyon effects or hyper-local point emissions cannot be resolved without localized micro-sensing.
5. **Class Imbalance on the Clean End of the Spectrum:**
   - The *Good* category exhibits limited recall (40.70%) due to low annual support (2.82% of ground station-days) and cloud obscuration during the rainy season.
6. **Feature Importance Represents Predictive Association, NOT Causality:**
   - Permutation importance measures predictive utility within the trained ensemble, not physical causality. While atmospheric boundary layer height is physically known to drive surface dispersion, feature rankings must be described as statistical associations.

---

## 21. Reproducibility and Audit Verification

All experimental workflows, datasets, and scripts are strictly deterministic and reproducible:
- **Random Seed:** Fixed globally at `seed = 42`.
- **Environment:** Standalone Python 3.14 environment with pinned dependencies documented in [requirements.txt](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/requirements.txt).
- **Execution Guide:** Step-by-step reproduction instructions are provided in [docs/FINAL_REPRODUCIBILITY_GUIDE.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/FINAL_REPRODUCIBILITY_GUIDE.md).
- **Automated Test Suite:** Complete repository test suite contains **149 passing unit tests** across 12 modules, covering dataset integrity, leakage prevention, statistical bootstrap calculations, and cartographic parity.

---

## 22. Conclusion

This study establishes a rigorous, leakage-safe spatio-temporal machine learning framework for classifying Delhi grid-level AQI category patterns across 2023. By coupling multi-source satellite observations (MODIS AOD, Sentinel-5P NO2) with atmospheric boundary layer thermodynamics (MERRA-2, ERA5), the Random Forest model achieves superior balanced classification performance (balanced accuracy 62.91%, severe recall 78.50%) compared to conventional spatial interpolation (IDW balanced accuracy 54.79%, severe recall 58.20%). Under spatial-block holdout testing, the model demonstrates robust spatial transferability, maintaining 79.31% severe recall in geographically unseen sectors. Full-grid inference over 1,137,340 grid-days captures known synoptic and seasonal pollution dynamics across Delhi NCT while preserving mathematical consistency, zero target leakage, and reproducible standards.

---

## 23. References with Verified Citations

1. **Central Pollution Control Board (CPCB), 2014.** *National Air Quality Index (NAQI) Final Report.* Ministry of Environment, Forest and Climate Change, Government of India, New Delhi.
2. **Breiman, L., 2001.** Random Forests. *Machine Learning*, 45(1), pp. 5–32. https://doi.org/10.1023/A:1010933404324
3. **Lyapustin, A., Wang, Y., Korkin, S., and Huang, D., 2018.** MODIS Collection 6 MAIAC algorithm. *Atmospheric Measurement Techniques*, 11(10), pp. 5741–5765. https://doi.org/10.5194/amt-11-5741-2018
4. **Veefkind, J.P., Aben, I., McMullan, K., Förster, H., de Vries, J., Otter, G., Claas, J., Eskes, H.J., de Haan, J.F., Kleipool, Q., and van Weele, M., 2012.** TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations of the atmospheric composition for climate, air quality and ozone layer applications. *Remote Sensing of Environment*, 120, pp. 70–83. https://doi.org/10.1016/j.rse.2011.09.027
5. **Gelaro, R., McCarty, W., Suárez, M.J., Todling, R., Molod, A., Takacs, L., Randles, C.A., Darmenov, A., Bosilovich, M.G., Reichle, R., and Wargan, K., 2017.** The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). *Journal of Climate*, 30(14), pp. 5419–5454. https://doi.org/10.1175/JCLI-D-16-0758.1
6. **Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C., Radu, R., Schepers, D., and Simmons, A., 2020.** The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), pp. 1999–2049. https://doi.org/10.1002/qj.3803
7. **Roberts, D.R., Bahn, V., Ciuti, S., Boyce, M.S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J.J., Schröder, B., Thuiller, W., and Warton, D.I., 2017.** Cross-validation strategies for data with temporal, spatial, hierarchical or phylogenetic structure. *Ecography*, 40(8), pp. 913–929. https://doi.org/10.1111/ecog.02881
8. **Guttikunda, S.K. and Goel, R., 2013.** Health impacts of particulate pollution in a megacity—Delhi, India. *Environmental Development*, 6, pp. 8–20. https://doi.org/10.1016/j.envdev.2012.12.002
9. **Dey, S., Girolamo, L.D., van Donkelaar, A., Tripathi, S.N., Gupta, T., and Mohan, M., 2012.** Variability of outdoor fine particulate (PM2.5) concentration in the Indian Subcontinent: A remote sensing approach. *Remote Sensing of Environment*, 127, pp. 153–161. https://doi.org/10.1016/j.rse.2012.08.021
10. **CPCB, 2023.** *Air Quality Data Management and Reporting Standards for Continuous Ambient Air Quality Monitoring Stations.* Central Pollution Control Board, Delhi.
