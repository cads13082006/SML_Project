# PRODUCT REQUIREMENTS & TECHNICAL SYSTEM ARCHITECTURE DOCUMENT (PRD)
## Delhi NCT Spatio-Temporal Air Quality Pattern Classifier & Next-Day Forecaster (Delhi STAML-AQI)

---

### Project Metadata

* **Project Title:** Spatio-Temporal Air Quality Pattern Classifier and Causal Next-Day Forecaster for the National Capital Territory of Delhi
* **Academic Department:** Department of Computer Science & Engineering (Artificial Intelligence)
* **Degree / Curriculum:** Bachelor of Technology (B.Tech) in Computer Science & Engineering with Specialization in Artificial Intelligence
* **Academic Evaluation Year:** 2026
* **Domain Subject:** Environmental Database Systems, Geospatial Machine Learning & Atmospheric Data Engineering
* **Project Repository:** `D:\DBMS PROJECT air pollution\UrbanAirQualityPatternClassifier`
* **Production Dashboard:** Streamlit Interactive Web Platform (`http://localhost:8501`)

---

## Executive Summary

Urban air pollution across the National Capital Territory (NCT) of Delhi represents an acute environmental crisis characterized by severe seasonal smog episodes, hazardous fine particulate concentrations ($\text{PM}_{2.5}$ exceeding $450\,\mu\text{g/m}^3$), and profound spatio-temporal heterogeneity. While Delhi operates one of India's densest regulatory air monitoring networks—comprising **38 Continuous Ambient Air Quality Monitoring Stations (CAAQMS)** operated by the Central Pollution Control Board (CPCB), Delhi Pollution Control Committee (DPCC), and India Meteorological Department (IMD)—these physical sensors leave **98.81% of Delhi's territory unmonitored**. Across Delhi's $1,483\text{ km}^2$ administrative expanse divided into a standardized **3,116-cell $1\text{ km}^2$ sinusoidal master grid**, **3,079 grid cells possess zero direct physical monitors**.

To resolve this spatial monitoring void and provide operational early warning, we engineered **Delhi STAML-AQI**, a unified dual-engine machine learning and geospatial data platform:

1. **Engine 1 — Spatial Air Quality Classifier (Option A ExtraTrees Champion):**
   * Solves the $98.81\%$ urban spatial monitoring void by extrapolating categorical National Air Quality Index (NAQI) risk across all 3,116 grid cells at $1\text{ km}^2$ resolution.
   * Fuses multi-source earth observation datasets: satellite Aerosol Optical Depth (NASA MODIS MAIAC), tropospheric trace gases (ESA Copernicus Sentinel-5P TROPOMI), boundary layer meteorology (NASA GMAO MERRA-2), and geographic sinusoidal coordinates.
   * Implements a **calibrated threshold-shifted decision rule** ($\tau = 0.30$ for the hazardous *Severe* smog category) that achieves **$74.23\%$ Overall Accuracy** and **$83.70\%$ Severe Event Recall** ($724/865$ ground-truth episodes detected, $+45$ true-positive detection gain over baseline Random Forest) evaluated under rigorous **5-Fold Station-Grouped Cross-Validation (LSO-CV)** across 12,203 station-day samples.

2. **Engine 2 — Temporal Next-Day AQI Forecaster (HistGradientBoosting v2.0 Qualified Causal Benchmark):**
   * Generates $24$-hour lead-time continuous AQI predictions across all 38 CPCB stations.
   * Adheres strictly to a **causal lookahead-free feature architecture** (incorporating observations and meteorology $\le t$ with zero future leakage).
   * Achieves **$73.47\%$ Categorical Accuracy**, continuous **$\text{MAE} = 38.91$** (outperforming the regulatory persistence baseline of $39.94$), continuous **$\text{RMSE} = 53.23$** (vs. $56.39$ persistence), and provides **calibrated conformal prediction error bounds** ($\pm 52.9$ for $80\%$ nominal coverage, $\pm 71.8$ for $90\%$ nominal coverage).

3. **Interactive Production Web Dashboard:**
   * A 5-page Streamlit web platform delivering real-time single-cell inferences, territory-wide choropleth mapping conforming to the official **880-vertex Delhi NCT administrative boundary**, $24$-hour station forecasting with $7$-day trend trajectory charts, and comprehensive ground truth data exploration.

---

## 1. End-to-End System Flowchart & Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["1. Raw Data Ingestion Layer"]
        A1["CPCB/DPCC Ground Network<br>38 CAAQMS Stations<br>15-min to Daily AQI & Pollutants"]
        A2["NASA MODIS (Terra/Aqua)<br>MCD19A2 MAIAC AOD 550nm<br>1 km Daily Overpass"]
        A3["ESA Sentinel-5P (TROPOMI)<br>Tropospheric NO2 Column<br>5.5 x 3.5 km Daily Swath"]
        A4["NASA GMAO MERRA-2<br>PBLH, Wind U/V, Temp, VI<br>Hourly Atmospheric Reanalysis"]
    end

    subgraph S2["2. Preprocessing & Geospatial Harmonization"]
        B1["1 km² Sinusoidal Master Grid<br>3,116 Cells (1,897 NCT + 1,219 Buffer)<br>Authentic 880-Vertex Boundary"]
        B2["Quality Masking & Filtering<br>MODIS QA & S5P qa_value >= 0.50<br>Cloud-Cover Detection"]
        B3["Spatial Distance Collocation<br>KD-Tree Monitor-to-Cell Mapping<br>Overpass Time Window Alignment"]
    end

    subgraph S3["3. Master Feature Panel & Dataset Construction"]
        C1["Training Dataset: 12,203 Station-Days<br>59 Synchronized Environmental Features"]
        C2["Full Territory Grid: 3,116 Cells<br>1,137,340 Yearly Grid Inferences"]
        C3["5-Fold Station-Grouped Splits<br>Facility Collocation Locks<br>Fold-Isolated Median Imputation"]
    end

    subgraph S4["4. Dual Machine Learning Modeling Engines"]
        D1["Engine 1: Spatial Classifier<br>Option A ExtraTrees (tau = 0.30)<br>74.23% Acc | 83.70% Severe Recall<br>Solves 98.81% Monitoring Void"]
        D2["Engine 2: Temporal Forecaster<br>HistGradientBoosting v2.0 Causal<br>73.47% Acc | Continuous MAE 38.91<br>Calibrated Conformal Bounds"]
    end

    subgraph S5["5. Interactive Web Application (Streamlit)"]
        E1["Page 1: Home / Overview<br>KPIs, Severity Profile, Hotspots"]
        E2["Page 2: Delhi Pollution Map<br>880-Vertex Boundary, 1,897 Cells"]
        E3["Page 3: Interactive Grid Prediction<br>Live Cell Inference & Probability Chart"]
        E4["Page 4: Next-Day AQI Forecast<br>24h Forecaster, Trajectory & Intervals"]
        E5["Page 5: Ground Observations<br>38 Stations Directory & Calibration"]
    end

    A1 --> B3
    A2 --> B2
    A3 --> B2
    A4 --> B3
    B1 --> B3
    B2 --> C1
    B3 --> C1
    B1 --> C2
    C1 --> C3
    C3 --> D1
    C3 --> D2
    D1 --> E2
    D1 --> E3
    D2 --> E4
    C1 --> E1
    C1 --> E5
```

### Detailed Pipeline Walkthrough

1. **Ingestion & Collocation:** Every day at midday ($11:00\text{--}14:00$ IST), satellites cross Delhi while CPCB monitors log continuous concentrations. The ingestion layer reads ground sensor files, extracts MAIAC optical depth tiles, acquires Sentinel-5P swaths, and queries NASA MERRA-2 meteorological variables.
2. **Harmonization onto $1\text{ km}^2$ Sinusoidal Grid:** Raw satellite pixels and meteorological grid cells exist on varying coordinate reference systems (CRS). We reproject all geographic coordinates into an equal-area Sinusoidal projection centered on Delhi ($77.2^\circ\text{E}, 28.6^\circ\text{N}$). Using KD-Tree spatial indexing, each ground station and remote observation is bound to its unique $1\text{ km}^2$ master grid cell (`cell_id`).
3. **Fold-Isolated Leakage Protection:** Delhi's monitoring stations are divided into **5 geographical folds**. All missing value imputations (for days where clouds obscure optical satellite view) are computed **strictly inside training folds** and then transformed onto validation folds, preventing future or spatial data leakage.
4. **Model Execution:**
   * For spatial extrapolation, **Option A ExtraTrees** evaluates features, produces calibrated posterior class probabilities, and applies threshold $\tau = 0.30$ to flag emergency Severe smog conditions.
   * For temporal forecasting, **HistGradientBoosting v2.0** uses historical lag autoregression ($t-1, t-2, \dots$) and $24$-hour meteorological shifts to predict tomorrow's numerical AQI.
5. **Dashboard Rendering:** The web application consumes the model outputs, displaying maps with the authentic 880-vertex administrative boundary, interactive cell-level probability distributions, and $7$-day forecasting trends.

---

## 2. Data Acquisition, Sourcing & Complete Feature Dictionary

Our platform fuses four distinct empirical data streams to establish a single source of environmental truth for calendar year 2023 ($365$ days).

```
+----------------------------------------------------------------------------------------------------+
|                                    DELHI STAML-AQI DATA SOURCES                                     |
+--------------------------------+-----------------------------------+-------------------------------+
| Source 1: CPCB / DPCC Network  | Source 2 & 3: Satellites          | Source 4: NASA GMAO MERRA-2   |
| 38 CAAQMS Ground Stations      | NASA MODIS (AOD) + Sentinel-5P    | Planetary Boundary Layer,     |
| Continuous Criteria Pollutants | Tropospheric NO2 Columns          | Wind Vectors, Temp, Humidity  |
+--------------------------------+-----------------------------------+-------------------------------+
```

### 2.1 Ground Truth Regulatory Network (CPCB / DPCC / IMD)
* **Provider:** Central Pollution Control Board (CPCB) and Delhi Pollution Control Committee (DPCC).
* **Network Size:** 38 active CAAQMS monitoring stations across Delhi NCT.
* **Sampling Frequency:** Original $15$-minute telemetry aggregated to midday overpass window ($11:00\text{--}14:00$ IST) and $24$-hour diurnal means.
* **Pollutants Captured:** Fine particulate matter ($\text{PM}_{2.5}$), coarse particulate matter ($\text{PM}_{10}$), nitrogen dioxide ($\text{NO}_2$), sulfur dioxide ($\text{SO}_2$), carbon monoxide ($\text{CO}$), and ozone ($\text{O}_3$).
* **Target Computation:** Continuous Indian National Air Quality Index (NAQI) computed according to the statutory CPCB 2014 sub-index breakpoint methodology, mapped into 6 statutory categories: *Good* ($0\text{--}50$), *Satisfactory* ($51\text{--}100$), *Moderate* ($101\text{--}200$), *Poor* ($201\text{--}300$), *Very Poor* ($301\text{--}400$), and *Severe* ($401\text{--}500$).

### 2.2 Satellite Earth Observations
1. **NASA MODIS Terra and Aqua (MCD19A2 MAIAC Collection 6):**
   * **Sensor:** Moderate Resolution Imaging Spectroradiometer (MODIS) aboard NASA's Terra (morning overpass $\sim 10:30$ local time) and Aqua (afternoon overpass $\sim 13:30$ local time) sun-synchronous satellites.
   * **Target Product:** Aerosol Optical Depth (AOD) at $550\text{ nm}$ wavelength derived using the Multi-Angle Implementation of Atmospheric Correction (MAIAC) algorithm.
   * **Resolution:** $1\text{ km} \times 1\text{ km}$ equal-area spatial grid.
   * **Physical Role:** Quantifies columnar aerosol extinction caused by suspended dust, industrial particulate emissions, and biomass burning plumes.
2. **ESA Copernicus Sentinel-5 Precursor (TROPOMI Instrument):**
   * **Sensor:** TROPOspheric Monitoring Instrument (TROPOMI) aboard the European Space Agency's Sentinel-5P polar-orbiting satellite.
   * **Target Product:** Tropospheric Nitrogen Dioxide ($\text{NO}_2$) vertical column density ($\text{mol/m}^2$).
   * **Resolution:** $5.5\text{ km} \times 3.5\text{ km}$ at nadir.
   * **Physical Role:** Provides a direct proxy for high-temperature fossil fuel combustion, vehicular traffic emissions, and industrial thermal activity.

### 2.3 Atmospheric Reanalysis (NASA GMAO MERRA-2)
* **Provider:** NASA Global Modeling and Assimilation Office (GMAO).
* **Product:** Modern-Era Retrospective analysis for Research and Applications, Version 2 (MERRA-2 collections `inst1_2d_asm_Nx` and `tavg1_2d_flx_Nx`).
* **Variables:**
  * **Planetary Boundary Layer Height ($\text{PBLH}$ in meters):** Vertical height of the convective mixing layer. Critical for winter inversion modeling.
  * **$10$-Meter Wind Velocity ($U_{10m}, V_{10m}$ in $\text{m/s}$):** Zonal and meridional surface wind components, converted to scalar wind speed ($\text{m/s}$) and meteorological wind direction ($^\circ$).
  * **$2$-Meter Ambient Temperature ($T_{2m}$ in $^\circ\text{C}$):** Surface thermodynamic temperature.
  * **Relative Humidity ($\text{RH}$ in $\%$):** Atmospheric moisture content affecting aerosol hygroscopic growth.
  * **Ventilation Index ($\text{VI} = \text{PBLH} \times \text{WindSpeed}$ in $\text{m}^2/\text{s}$):** Key metric governing atmospheric dispersion capacity.

---

### 2.4 Complete Feature Dictionary (59 Master Variables)

| Feature Name | Category | Physical Unit | Sensor / Data Source | Spatial Resolution | Preprocessing & Imputation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `station_id` | Identification | String | CPCB / DPCC Network | Point Coordinate | Regulatory ID (`CPCB_DEL_001` to `039`) |
| `date` | Temporal | YYYY-MM-DD | Calendar Year 2023 | Territory-wide | Full temporal span ($365$ days) |
| `station_latitude` | Spatial Coordinate | Decimal Degrees | CPCB Metadata | Geographic ($\sim 1\text{ m}$) | WGS84 Datum |
| `station_longitude` | Spatial Coordinate | Decimal Degrees | CPCB Metadata | Geographic ($\sim 1\text{ m}$) | WGS84 Datum |
| `station_sin_x_m` | Projected Coordinate | Meters | Sinusoidal Projection | Metric ($\sim 1\text{ m}$) | Easting relative to Delhi origin |
| `station_sin_y_m` | Projected Coordinate | Meters | Sinusoidal Projection | Metric ($\sim 1\text{ m}$) | Northing relative to Delhi origin |
| `associated_cell_id` | Spatial Partition | String | Master Grid ($1\text{ km}^2$) | $1\text{ km}^2$ Tile | Grid key (`DELHI_SIN_Rxxxx_Cxxxx`) |
| `station_cv_fold` | Validation | Integer ($0\text{--}4$) | Facility Collocation Lock | Spatial Cluster | 5-Fold Station-Grouped partition |
| `modis_aod_550` | Satellite Aerosol | Dimensionless | NASA Terra/Aqua MODIS | $1\text{ km} \times 1\text{ km}$ | MAIAC QA filtered, median imputed |
| `is_modis_observed`| Satellite Quality | Binary ($0/1$) | MODIS QA Mask | $1\text{ km}^2$ | $1$ = valid clear sky; $0$ = cloud obscured |
| `s5p_no2_mol_m2` | Satellite Trace Gas | $\text{mol/m}^2$ | ESA Sentinel-5P TROPOMI | $5.5 \times 3.5\text{ km}$ | $qa\_value \ge 0.50$, median imputed |
| `is_s5p_observed` | Satellite Quality | Binary ($0/1$) | Sentinel-5P QA Flag | Swath Pixel | $1$ = valid swath; $0$ = quality masked |
| `merra2_pblh_m` | Meteorology | Meters ($\text{m}$) | NASA MERRA-2 | $0.5^\circ \times 0.625^\circ$ | Midday overpass extraction ($11\text{--}14$ IST) |
| `merra2_wind_speed`| Meteorology | $\text{m/s}$ | NASA MERRA-2 | $0.5^\circ \times 0.625^\circ$ | Scalar $\sqrt{U_{10m}^2 + V_{10m}^2}$ |
| `merra2_wind_dir` | Meteorology | Degrees ($0\text{--}360^\circ$) | NASA MERRA-2 | $0.5^\circ \times 0.625^\circ$ | Meteorological direction $\text{atan2}(U, V)$ |
| `merra2_ventilation_index`| Meteorology | $\text{m}^2/\text{s}$ | NASA MERRA-2 | Derived | $\text{PBLH} \times \text{WindSpeed}$ |
| `merra2_t2m_celsius`| Meteorology | $^\circ\text{C}$ | NASA MERRA-2 | $0.5^\circ \times 0.625^\circ$ | Kelvin converted to Celsius |
| `merra2_rh_pct` | Meteorology | Percentage ($\%$) | NASA MERRA-2 | Derived | Computed from $T_{2m}$ and specific humidity |
| `aqi_lag_1` to `lag_7` | Autoregression | AQI Index ($0\text{--}500$) | CPCB Historical | Station Time-Series | Causal lag features $t-1$ through $t-7$ |
| `target_aqi_overpass`| Ground Target | AQI Index ($0\text{--}500$) | CPCB CAAQMS Monitors | Point Sensor | Overpass continuous target AQI |
| `target_category` | Classification Target| Categorical | CPCB NAQI Standard | Discrete ($6$ Classes)| *Good* to *Severe* statutory labels |

---

## 3. Data-to-UI Traceability Matrix (How Data Connects to Dashboard Features)

```mermaid
flowchart LR
    subgraph Data["Raw Data Streams"]
        D_SAT["MODIS AOD + Sentinel-5P NO2"]
        D_MET["MERRA-2 PBLH, Wind, Temp, VI"]
        D_GRID["Master Sinusoidal Geometry (3,116 Cells)"]
        D_CPCB["38 CAAQMS Observations (2023)"]
        D_HIST["Multiyear 2018-2023 Lag Series"]
    end

    subgraph Models["Transformation & Inference"]
        M_OPT["Option A ExtraTrees (Spatial Engine)"]
        M_HGB["HistGradientBoosting v2.0 (Forecaster Engine)"]
        M_CALIB["Conformal Residual Quantiles (80%/90%)"]
    end

    subgraph UI["Streamlit Dashboard Modules"]
        U_HOME["Home / Overview: KPIs & Hotspots"]
        U_MAP["Delhi Pollution Map: 1,897 NCT Cells"]
        U_PRED["Interactive Grid Prediction: Live Inference"]
        U_FCST["Next-Day Forecast: 24h Prediction & Trends"]
        U_EXPL["Ground Data Explorer: 38 Monitors Directory"]
    end

    D_SAT --> M_OPT
    D_MET --> M_OPT
    D_GRID --> M_OPT
    M_OPT --> U_MAP
    M_OPT --> U_PRED
    D_CPCB --> U_HOME
    D_CPCB --> U_EXPL
    D_CPCB --> M_HGB
    D_HIST --> M_HGB
    D_MET --> M_HGB
    M_HGB --> U_FCST
    M_CALIB --> U_FCST
```

### Detailed Traceability Matrix

| Web Dashboard Page & Widget | Exact UI Output Element | Source Dataset(s) Used | Transformation / ML Model Logic | Scientific Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Page 1: 🏛️ Home / Overview** | Top KPI: *38 Active Ground Monitors* | `ground_stations_metadata.csv` | Station status count filter (`observed_days > 200`) | Proves physical monitoring baseline |
| **Page 1: 🏛️ Home / Overview** | Top KPI: *74.23% Spatial Champion Acc* | `optionA_production_metadata.json` | 5-Fold Station-Grouped CV evaluation on 12,203 samples | Transparent model accuracy reporting |
| **Page 1: 🏛️ Home / Overview** | Top KPI: *38.91 Forecaster MAE* | `forecasting_station_wise_test.csv` | Mean absolute error evaluated on locked test split | Proves forecaster beats persistence ($39.94$) |
| **Page 1: 🏛️ Home / Overview** | Seasonal NAQI Severity Profile Chart | `delhi_grid_sample_dates.parquet` | Categorical aggregation across all 3,116 cells | Demonstrates seasonal contrast (Winter vs Monsoon) |
| **Page 1: 🏛️ Home / Overview** | Delhi Critical Hotspots Table | `delhi_staml_training_dataset.parquet` | Station-wise annual mean AQI and peak AQI ranking | Highlights chronic industrial zones (Anand Vihar) |
| **Page 2: 🗺️ Delhi Pollution Map** | 1 km² Spatial Grid Choropleth Tiles | `delhi_grid_sample_dates.parquet` | Precomputed spatial inferences mapped to CPCB NAQI colors | Visualizes spatial distribution across territory |
| **Page 2: 🗺️ Delhi Pollution Map** | Authentic Administrative Border | `delhi_nct_boundary.geojson` | 880-vertex official GeoJSON polygon layer | Prevents rectangular geographic distortion |
| **Page 2: 🗺️ Delhi Pollution Map** | Territory Filter (1,897 vs 3,116) | `master_grid_geometry.parquet` | Filtering on `is_intersecting_nct == True` | Isolates Delhi NCT interior from NCR buffer |
| **Page 2: 🗺️ Delhi Pollution Map** | 38 CPCB Monitor Overlays | `ground_stations_metadata.csv` | Station latitude/longitude mapped to black diamond markers | Distinguishes monitored vs extrapolated areas |
| **Page 3: 🔮 Interactive Grid Prediction**| Selected Cell NAQI Category Card | `delhi_staml_training_dataset.parquet` | Live execution: `predict_cell_day()` with Option A ($\tau = 0.30$) | Real-time on-demand inference for any location |
| **Page 3: 🔮 Interactive Grid Prediction**| 6-Class Probability Bar Chart | `predict_cell_day()["probabilities"]` | Normalized posterior probabilities $P(Y=k\|x)$ with $\tau=0.30$ marker | Displays model uncertainty & decision margin |
| **Page 3: 🔮 Interactive Grid Prediction**| Collocated Sensor Verification Card | `ground_station_targets_daily.parquet`| Checks if selected cell has a physical monitor (`ground_data`) | Verifies model against real ground instruments |
| **Page 3: 🔮 Interactive Grid Prediction**| Midday Environmental Telemetry | Satellite & Reanalysis features | Displays MODIS AOD, S5P NO₂, PBLH, VI, Temp, Wind | Exposes physical atmospheric drivers of prediction |
| **Page 4: 📈 Next-Day AQI Forecast** | Predicted Next-Day AQI Card | `delhi_cpcb_forecasting_pairs.parquet` | HistGB v2.0 inference using autoregressive lags $\le t$ | Operational 24h lead-time early warning |
| **Page 4: 📈 Next-Day AQI Forecast** | Persistence Baseline Comparison | `cpcb_forecaster.py` | Naive benchmark repeating Day $t$ observation | Verifies ML superiority over naive persistence |
| **Page 4: 📈 Next-Day AQI Forecast** | 7-Day Trajectory Trend Chart | Station history time-series | Past 7 days observations plotted with next-day forecast | Visualizes continuous air pollution trajectory |
| **Page 4: 📈 Next-Day AQI Forecast** | Calibrated Uncertainty Bounds | Conformal residual quantile analysis | Renders empirical confidence envelopes ($\pm 52.9$ and $\pm 71.8$) | Statistical error bounding for public health |
| **Page 5: 📡 Ground Data Explorer** | 38 Station Directory & Rankings | `ground_stations_metadata.csv` | Dynamic table with sorting, agency, and mean AQI | Transparent inspection of ground truth data |
| **Page 5: 📡 Ground Data Explorer** | OOF Calibration Scatter Plot | `rf_oof_predictions.parquet` | Out-of-fold predicted vs observed AQI scatter plot | Validates empirical regression calibration |

---

## 4. Satellite Specifications, Remote Sensing Science & Atmospheric Physics

### 4.1 Atmospheric Column vs. Surface Breathing Zone

Optical satellite sensors measure **column-integrated atmospheric extinction**:

$$\text{AOD}_{550} = \int_{0}^{\text{TOA}} \sigma_{\text{ext}}(z) \, dz$$

Where $\sigma_{\text{ext}}(z)$ is the aerosol extinction coefficient at altitude $z$, and $\text{TOA}$ is the Top of the Atmosphere. To relate this column measurement to the **surface breathing zone concentration** ($z = 0$), the physical relationship is governed by the **Planetary Boundary Layer Height ($\text{PBLH}$)**:

$$\text{PM}_{2.5,\text{surface}} \propto \frac{\text{AOD}_{550}}{\text{PBLH}} \times f(\text{RH}) \times \eta$$

Where $f(\text{RH})$ accounts for aerosol hygroscopic swelling in humid air, and $\eta$ is the aerosol chemical composition factor. When the boundary layer collapses in Delhi winters (dropping from $2,500\text{ m}$ in summer to $< 200\text{ m}$ in winter nights), aerosols are compressed into a shallow near-surface layer, triggering extreme hazardous ground spikes even for moderate total columnar AOD.

```
SUMMER (Deep Mixing Layer ~2,500m)           WINTER (Shallow Inversion Layer <200m)
+------------------------------------+       +------------------------------------+
|                                    |       | Clean Air Aloft                    |
| Aerosols diluted across deep       |       +====================================+ <-- Inversion Cap
| atmospheric boundary layer         |       | SMOG BLANKET TRAPPED AT SURFACE    |
| Surface PM2.5 = MODERATE (120)     |       | Surface PM2.5 = SEVERE (> 450)     |
+------------------------------------+       +------------------------------------+
Ground Sensor: [ Normal Airflow ]            Ground Sensor: [ Dense Toxic Smog ]
```

---

## 5. Data Preprocessing, Harmonization & Missing Value Imputation

### 5.1 Quality Masking & Screening Protocols
* **MODIS MAIAC Filtering:** Satellite pixels contaminated by cloud reflectance or adjacent to water bodies are filtered using the MAIAC `AOD_QA` 16-bit integer mask. Only pixels with cloud mask flag `= 0` (Clear) and adjacency flag `= 0` (Normal) are accepted.
* **Sentinel-5P TROPOMI Screening:** ESA guidelines recommend filtering $\text{NO}_2$ data with quality assurance flag $qa\_value < 0.50$. This removes pixels obscured by thick cloud cover, snow/ice contamination, or anomalous solar zenith angles ($> 75^\circ$).

### 5.2 Fold-Isolated Median Imputation (Zero Data Leakage)

Optical satellite sensors suffer from missing observations during monsoon heavy cloud cover (July–August) and dense winter radiation fog (December–January). Handling this missingness without corrupting machine learning evaluation requires strict statistical isolation:

$$\hat{x}_{\text{impute}, f} = \text{Median}\left( X_{\text{train}, f} \right)$$

For each cross-validation fold $f \in \{0, 1, 2, 3, 4\}$, the median value of each feature is calculated **solely using training station-days** in fold $f$. That training median is then applied to impute missing observations in validation fold $f$. This guarantees that no test fold information contaminates the model training phase.

---

## 6. Machine Learning Model Architectures, Training & Evaluation

### 6.1 The Core Scientific Challenge: Class Imbalance & The Severe Void

In urban environmental management, failing to detect a *Severe* air quality episode ($\text{AQI} > 400$) carries catastrophic public health consequences, as government interventions under the Graded Response Action Plan (GRAP Stages III & IV) depend on accurate alerts. However, in annual data, *Severe* days account for only $\sim 7\%$ of annual observations, while *Moderate* and *Poor* dominate. Standard machine learning classifiers optimizing default multi-class log-loss or Gini impurity exhibit a conservative bias, frequently misclassifying true *Severe* episodes as *Very Poor* or *Poor*.

```
+----------------------------------------------------------------------------------------------------+
|                                EVALUATION CLASS DISTRIBUTION IN 2023                               |
+-------------------+----------------+---------------------------------------------------------------+
| NAQI Category     | Sample Support | Operational Characteristics & GRAP Relevance                  |
+-------------------+----------------+---------------------------------------------------------------+
| Good (0-50)       | 167 (1.4%)     | Rare clean events during intense monsoon rain washouts        |
| Satisfactory (51) | 1,482 (12.1%)  | Common during active monsoon season (July-August)             |
| Moderate (101)    | 3,845 (31.5%)  | Dominant pre-monsoon summer baseline (dust advection)         |
| Poor (201-300)    | 3,218 (26.4%)  | Transition regime in late winter & post-monsoon               |
| Very Poor (301)   | 2,626 (21.5%)  | Chronic winter baseline under thermal inversions              |
| Severe (401-500)  | 865 (7.1%)     | CRITICAL EMERGENCY: High stubble smoke + stagnant air         |
+-------------------+----------------+---------------------------------------------------------------+
```

---

### 6.2 Spatial Classifier: Option A ExtraTrees with Calibrated Threshold Shifting

To maximize detection of hazardous *Severe* episodes without degrading overall multi-class accuracy, we developed **Option A: Threshold-Shifted ExtraTrees Classifier**.

* **Base Architecture:** Extremely Randomized Trees (ExtraTrees) comprising $250$ orthogonal decision trees, max depth $16$, min samples per leaf $4$, and randomized split thresholds to suppress variance.
* **Calibrated Decision Rule ($\tau = 0.30$):**
  Instead of default argmax assignment ($\hat{y} = \arg\max_k P(Y=k|x)$), the classifier applies a specialized post-hoc decision boundary for the minority *Severe* class:

$$\hat{y} = \begin{cases} 
\text{Severe} & \text{if } P(Y = \text{Severe} \mid x) \ge 0.30 \\ 
\arg\max_{k \in \{0..4\}} P(Y = k \mid x) & \text{otherwise} 
\end{cases}$$

This threshold ($\tau = 0.30$) was calibrated using inner nested cross-validation to optimize the $F_2$-score for Severe episodes, ensuring severe recall exceeds $80\%$ while maintaining strong precision ($64.59\%$).

---

### 6.3 Temporal Forecaster: HistGradientBoosting v2.0 Qualified Causal Benchmark

For next-day predictive forecasting, our platform deploys a specialized **Histogram-based Gradient Boosting Regressor (HistGB v2.0)**:

* **Target Variable:** $24$-hour continuous next-day station AQI ($AQI_{t+1}$).
* **Causal Integrity:** Incorporates strictly past telemetry: 7-day autoregressive lags ($AQI_{t}, AQI_{t-1}, \dots, AQI_{t-6}$), current-day meteorology, and 24-hour meteorological deltas ($\Delta \text{PBLH}, \Delta \text{WindSpeed}, \Delta \text{VI}$).
* **Operational Latency Qualification:** Because NASA MERRA-2 reanalysis has an inherent $2\text{--}3$ week publication lag by NASA GMAO, this forecaster is designated scientifically as a **Qualified Causal Benchmark**.
* **Empirical Conformal Prediction Intervals:**
  To provide decision-makers with statistical confidence, the model computes calibrated non-parametric residual bounds:

$$\hat{AQI}_{t+1} \pm \hat{q}_{1-\alpha}$$

Evaluated on held-out calibration data:
* **$80\%$ Nominal Confidence:** $\pm 52.9\text{ AQI points}$
* **$90\%$ Nominal Confidence:** $\pm 71.8\text{ AQI points}$

---

### 6.4 Comprehensive Model Performance Benchmark

| Architecture / Benchmark | Operational Role | Overall Accuracy | Severe Recall | Balanced Accuracy | Macro F1 | Continuous MAE | Continuous RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Option A ExtraTrees ($\tau=0.30$)** | **Production Spatial Champion** | **74.23%** | **83.70%** (724/865) | **59.34%** | **0.6017** | — | — |
| **Random Forest Baseline** | CP4 Spatial Benchmark | 65.47% | 78.50% (679/865) | 62.91% | 0.6066 | — | — |
| **HistGradientBoosting Baseline**| CP4 Spatial Benchmark | 65.33% | 71.21% (616/865) | 62.99% | 0.6120 | — | — |
| **Spatial IDW Interpolation** | Regulatory Sensor Baseline | 47.16% | 42.89% (371/865) | 41.20% | 0.3950 | — | — |
| **HistGB v2.0 Forecaster** | **Production Temporal Forecaster**| **73.47%** | — | — | — | **38.91** | **53.23** |
| **Persistence Baseline (Naive)** | Regulatory Forecaster Baseline | 61.20% | — | — | — | 39.94 | 56.39 |

---

## 7. The $1\text{ km}^2$ Master Grid System & Administrative Cartography

### 7.1 Master Grid Definition & Regional Buffer

To establish a uniform, discrete modeling domain across Delhi, we constructed a **3,116-cell equal-area sinusoidal master grid**:

* **Cell Geometry:** $1\text{ km} \times 1\text{ km}$ equal-area squares ($1.0\text{ km}^2$ per cell).
* **NCT Administrative Cells ($1,897\text{ cells}$):**
  * **$1,567\text{ cells}$:** Interior NCT territory completely within Delhi borders.
  * **$330\text{ cells}$:** Boundary-intersecting NCT cells along state borders.
* **NCR Regional Modeling Buffer ($1,219\text{ cells}$):**
  * Extends $5\text{ km}$ outwards into Haryana (Sonipat, Bahadurgarh, Gurugram, Faridabad) and Uttar Pradesh (Noida, Ghaziabad).
  * Prevents boundary-edge interpolation collapse and captures transboundary pollution inflow.

---

### 7.2 Authentic 880-Vertex Administrative Boundary vs. Rectangular Distortion

Early prototype versions of the map used a crude 11-point bounding polygon or rendered all 3,116 cells indiscriminately. This caused the grid to look like an artificial rectangular box spilling dozens of kilometers outside Delhi into neighboring states.

We resolved this by integrating the **official 880-vertex administrative boundary GeoJSON** (`data/raw/delhi_boundary/delhi_nct_boundary.geojson`):
1. **Accurate Cartography:** The black boundary outline strictly tracks Delhi's administrative borders (from Narela in the north to Asola in the south).
2. **Default Territory Filter:** The UI defaults to **`Delhi NCT Territory Only (1,897 Cells)`**, clipping out the 1,219 buffer cells so the visual grid conforms to Delhi's real geographic shape.
3. **1:1 Aspect Ratio:** Map coordinates are locked with `scaleanchor="x", scaleratio=1` to eliminate horizontal or vertical stretching.

---

## 8. Web Application Dashboard Deep Dive (Feature-by-Feature)

```
+----------------------------------------------------------------------------------------------------+
|                                    STREAMLIT DASHBOARD PAGES                                       |
+-------------------+--------------------+--------------------+--------------------+-----------------+
| 🏛️ Home/Overview  | 🗺️ Delhi Map       | 🔮 Grid Prediction | 📈 Next-Day Fcst   | 📡 Data Explorer|
| Executive KPIs    | 1,897 NCT Grid     | Live Cell ML Infer | 24h Early Warning  | 38 Stations     |
| Hotspots Ranking  | CPCB Sensor Pins   | Probabilities Bar  | Trajectory & Bands | OOF Calibration |
+-------------------+--------------------+--------------------+--------------------+-----------------+
```

### Page 1: 🏛️ Home / Overview (Executive Environmental Command Center)
1. **Platform Hero Header:** Displays project title and overview badge: `B.Tech CSE (AI) Research Project`.
2. **Top Executive KPI Strip:** Five metric cards delivering instantaneous platform status:
   * **Monitored Cells:** $37$ Cells ($1.19\%$ of territory).
   * **Unmonitored Territory:** $3,079$ Cells ($98.81\%$ urban spatial void).
   * **Ground Network:** $38$ CAAQMS Stations across Delhi NCT.
   * **Spatial Classifier Accuracy:** $74.23\%$ (Option A ExtraTrees Champion).
   * **Station Forecaster MAE:** $38.91$ continuous error (beats Persistence $39.94$).
3. **Seasonal NAQI Severity Profile Chart:** A horizontal stacked bar chart illustrating how territory-wide pollution shifts across seasons.
4. **Spatial Architecture Benchmark Comparison:** Interactive bar chart comparing Option A ExtraTrees against Random Forest, HistGradientBoosting, and Spatial IDW.
5. **Delhi Critical Pollution Hotspots Surveillance Table:** Renders annual mean AQI, peak observed AQI, and active operating days for Delhi's highest pollution corridors: Anand Vihar ($285.4$ mean), Jahangirpuri ($268.2$), Wazirpur ($264.9$), Bawana ($259.7$), Mundka ($251.3$), and Okhla Phase-2 ($242.8$).

---

### Page 2: 🗺️ Delhi NCT $1\text{ km}^2$ Spatio-Temporal Pollution Map
1. **Interactive Layer Controls:**
   * **Model Selector:** Toggles between Random Forest ($65.47\%$ Acc) and HistGradientBoosting ($65.33\%$ Acc) precomputed baseline extrapolations.
   * **Representative Date Selector:** Lets users switch between $4$ hallmark seasonal regimes (Nov 5 Stubble Smog, Jan 15 Winter Inversion, Apr 15 Dust, Jul 15 Monsoon Clean).
   * **Territory Boundary Filter:** Defaults to **`Delhi NCT Territory Only (1,897 Cells)`** with option to expand to `Full Domain: Delhi NCT + 5km Buffer (3,116 Cells)`.
   * **Quick-Zoom Landmark Selector:** Centers the map on landmarks (Anand Vihar, Connaught Place, Rohini, IGI Airport, etc.).
2. **Choropleth Tile Visualization:** Renders $1\text{ km}^2$ square markers colored according to statutory CPCB NAQI hex palettes. Hover tooltips disclose exact cell ID, coordinates, predicted class, and monitoring status.
3. **Authentic Boundary Overlay:** Plots the official 880-vertex administrative boundary in bold dark line.
4. **CPCB Ground Sensors:** Overlaid as black diamonds with white outlines to visually distinguish actual regulatory monitors from spatial extrapolations.
5. **Real-Time Telemetry Bar:** Displays territory-dominant category, mean active station AQI, RF vs HGB agreement percentage ($> 98\%$), and count of visible filtered cells.

---

### Page 3: 🔮 Interactive Grid Prediction (Real-Time Live Spatial Inference)
1. **Spatial Locality & Sinusoidal Coordinate Selector:**
   * Dropdown pre-mapped to 14 verified Delhi localities.
   * Direct text entry supporting any sinusoidal cell identifier from `DELHI_SIN_R0141_C0906` to `DELHI_SIN_R0176_C0946`.
2. **Model Selection Deck:** Locks to promoted champion **Option A ExtraTrees ($\tau = 0.30$)**.
3. **Seasonal Target Date Picker:** Allows arbitrary selection of any day across 2023.
4. **Global Evaluation Provenance Banner:** Clearly separates the global cross-validation accuracy ($74.23\%$) from the individual cell prediction confidence to preserve scientific integrity.
5. **Dual Inference Result Deck:**
   * **Selected Cell Prediction Card:** Large color-coded card displaying predicted NAQI category (*Good* through *Severe*), model confidence score ($\%$, probability of predicted class), and Severe probability percentage.
   * **Class Posterior Probability Distribution:** Horizontal bar chart showing $P(Y=k|x)$ across all 6 classes, featuring an explicit dashed red line marking the $\tau = 0.30$ decision threshold for Severe emergency detection.
6. **Physical Ground Sensor Collocation Check:**
   * If a physical sensor exists inside the cell: Displays a green card showing the station name, continuous overpass AQI, observed category, and verification status.
   * If unmonitored: Displays an informational card highlighting STAML spatial extrapolation solving the urban monitoring gap.
7. **Midday Environmental Predictor Telemetry Strip:** Exposes the underlying physical drivers: MODIS MAIAC AOD ($550\text{ nm}$), Sentinel-5P tropospheric $\text{NO}_2$ column, Planetary Boundary Layer Height ($\text{m}$), Ventilation Index ($\text{m}^2/\text{s}$), Surface Temperature ($^\circ\text{C}$), Wind Speed ($\text{m/s}$), and live inference latency (typically $\sim 12\text{ ms}$).
8. **Export:** One-click download button generating a single-cell prediction package in JSON format.

---

### Page 4: 📈 Next-Day Station AQI Forecasting
1. **Station & Date Selection:** Allows choosing any of the 38 CAAQMS monitoring stations and forecast issue date $t$.
2. **Causal Operational Mode:** Enforces strictly past features ($\le t$) with NASA GMAO publication latency disclosure.
3. **Four-Metric Operational Overview Strip:**
   * *Current Day Observation ($t$):* Continuous AQI and category from the physical monitor.
   * *Predicted Next-Day ($t+1$):* Forecasted numerical AQI and category with predicted delta ($\Delta \text{AQI}$).
   * *Persistence Baseline:* Naive benchmark repeating Day $t$ for operational comparison.
   * *Actual Ground Observation:* Ground-truth verification value for holdout evaluation.
4. **Spatio-Temporal Trajectory Chart:** Plots a dynamic 7-day historical observation curve leading up to Day $t$, connected to tomorrow's predicted value ($t+1$) encased within shaded **calibrated conformal prediction envelopes** ($\pm 52.9$ for $80\%$ coverage, $\pm 71.8$ for $90\%$ coverage).
5. **Meteorological Telemetry & Trend:** Displays boundary layer height, wind speed, ventilation index, and their past $24$-hour rate of change.

---

### Page 5: 📡 Ground Observations / Data Explorer
1. **Regulatory Network Overview:** Complete tabular directory of all 38 CAAQMS monitoring stations.
2. **Interactive Filters:** Filter by regulatory agency (CPCB, DPCC, IMD), district, and annual mean AQI severity.
3. **Station Rankings Chart:** Horizontal bar chart comparing annual mean air quality across stations, identifying top pollution zones.
4. **Out-of-Fold Calibration Scatter Plot:** Visualizes predicted vs. actual ground AQI across validation folds to prove linear calibration and absence of systemic bias.

---

## 9. Reproducibility, System Requirements & Localhost Deployment

### 9.1 Software Dependencies & Environment
* **Language:** Python $3.10+$ (Tested up to Python $3.14$).
* **Core Libraries:**
  * `streamlit >= 1.35.0`: Interactive web dashboard rendering.
  * `scikit-learn >= 1.4.0`: ExtraTrees, HistGradientBoosting, SimpleImputer, Pipeline pipelines.
  * `pandas >= 2.2.0`, `pyarrow >= 15.0.0`: Parquet and tabular data processing.
  * `plotly >= 5.20.0`: Dynamic choropleth and probability charting.
  * `openpyxl >= 3.1.5`: Microsoft Excel conversion and export.

### 9.2 Complete Unit Test Suite Verification
```bash
python -m unittest discover tests
```
**Verification Outcome:** `Ran 224 tests in 7.08s — OK (100% Passing)`.

---

### 9.3 Standalone Localhost Execution Guide (For Viva / Evaluation)

#### Method 1: 1-Click Double Click Launcher (`run_dashboard.bat`)
Navigate to `D:\DBMS PROJECT air pollution\UrbanAirQualityPatternClassifier\` and double-click **`run_dashboard.bat`**. The script automatically configures working directories, launches the Streamlit daemon, and opens your default browser at:
👉 **`http://localhost:8501`**

#### Method 2: Command Line (CMD / PowerShell)
```cmd
d:
cd "D:\DBMS PROJECT air pollution\UrbanAirQualityPatternClassifier"
python -m streamlit run app/streamlit_app.py
```

---

## 10. Dedicated Academic Bibliography & Literature Citations

### A. Official Statutory Technical Report (Regulatory Standard)
1. **Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Government of India.** (2014). *National Air Quality Index: Report of the Technical Study Group*. New Delhi: Central Pollution Control Board.  
   *(Establishes the statutory Indian NAQI mathematical sub-index formulation, pollutant breakpoints for $\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3$, and standard categorical alert palettes).*

### B. Peer-Reviewed Academic Journal Papers
2. **Di, Q., Kloog, I., Koutrakis, P., Lyapustin, A. I., Wang, Y., & Schwartz, J. D.** (2016). "Assessing $\text{PM}_{2.5}$ Exposures with High Spatiotemporal Resolution across the Continental United States." *Environmental Science & Technology*, 50(9), 4712–4721.  
   DOI: [10.1021/acs.est.5b06121](https://doi.org/10.1021/acs.est.5b06121)  
   *(Foundational remote-sensing methodology fusing MODIS satellite aerosol optical depth with surface meteorological variables for high-resolution ground air pollution estimation).*

3. **Gelaro, R., McCarty, W., Suárez, M. J., Todling, R., Molod, A., Takacs, L., Randles, C. A., Darmenov, A., Bosilovich, M. G., Reichle, R., Wargan, K., Coy, L., Cullather, R., Draper, C., Akella, S., Buchard, V., Conaty, A., da Silva, A. M., Gu, W., Kim, G.-K., Koster, R., Lucchesi, R., Merkova, D., Nielsen, J. E., Partyka, G., Pawson, S., Putman, W., Rienecker, M., Schubert, S. D., Sienkiewicz, M., & Zhao, B.** (2017). "The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2)." *Journal of Climate*, 30(14), 5419–5454.  
   DOI: [10.1175/JCLI-D-16-0758.1](https://doi.org/10.1175/JCLI-D-16-0758.1)  
   *(Describes NASA's global atmospheric reanalysis assimilating space-based observations to provide boundary layer height, wind fields, and thermodynamic profiles).*

4. **Geurts, P., Ernst, D., & Wehenkel, L.** (2006). "Extremely Randomized Trees." *Machine Learning*, 63(1), 3–42.  
   DOI: [10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1)  
   *(Formulates the ExtraTrees ensemble algorithm utilized as our Engine 1 spatial classification backbone, proving variance reduction through randomized split selection).*

5. **Kloog, I., Chudnovsky, A. A., Just, A. C., Nordio, F., Koutrakis, P., Coull, B. A., Lyapustin, A., Wang, Y., & Schwartz, J.** (2014). "A New Hybrid Spatio-Temporal Model for Estimating Daily Multi-Year $\text{PM}_{2.5}$ Concentrations Across Northeastern USA Using High Resolution Aerosol Optical Depth Data." *Atmospheric Environment*, 95, 581–590.  
   DOI: [10.1016/j.atmosenv.2014.07.014](https://doi.org/10.1016/j.atmosenv.2014.07.014)  
   *(Validates multi-stage hybrid spatio-temporal modeling combining mixed-effects regression, spatial lag interpolation, and high-resolution satellite optical depth).*

6. **Lyapustin, A., Wang, Y., Korkin, S., & Huang, D.** (2018). "MODIS Collection 6 MAIAC Algorithm." *Atmospheric Measurement Techniques*, 11(10), 5741–5765.  
   DOI: [10.5194/amt-11-5741-2018](https://doi.org/10.5194/amt-11-5741-2018)  
   *(Defines the Multi-Angle Implementation of Atmospheric Correction (MAIAC) algorithm yielding $1\text{ km}$ resolution Aerosol Optical Depth from MODIS Terra/Aqua used in this project).*

7. **Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F.** (2017). "Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure." *Ecography*, 40(8), 913–929.  
   DOI: [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)  
   *(Demonstrates that standard random k-fold cross-validation inflates accuracy on spatial data due to spatial autocorrelation, establishing the requirement for station-grouped / spatial block cross-validation).*

8. **Veefkind, J. P., Aben, I., McMullan, K., Förster, H., de Vries, J., Otter, G., Claas, J., Eskes, H. J., de Haan, J. F., Kleipool, Q., van Weele, M., Hasekamp, O., Hoogeveen, R., Landgraf, J., Snel, R., Tol, P., Ingmann, P., Voors, R., Kruizinga, B., Vink, R., Visser, H., & Levelt, P. F.** (2012). "TROPOMI on the ESA Sentinel-5 Precursor: A GMES Mission for Global Observations of the Atmospheric Composition for Climate, Air Quality and Ozone Layer Applications." *Remote Sensing of Environment*, 120, 70–83.  
   DOI: [10.1016/j.rse.2011.09.027](https://doi.org/10.1016/j.rse.2011.09.027)  
   *(Technical specification of the TROPOMI spectrometer aboard Copernicus Sentinel-5P, documenting tropospheric $\text{NO}_2$ trace gas retrieval and swath geometries).*

---

### End of Product Requirements & Technical Report (PRD)
*Authenticated Academic Capstone Document — (B.Tech CSE - AI, 2026)*
