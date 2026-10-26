# Checkpoint 0: Project Scope, Scientific Architecture, and System Configuration

## 1. Project Identity & Objective
- **Project Title:** Urban Air Quality Pattern Classifier
- **Domain:** Spatial Statistics, Remote Sensing, GIS, and Machine Learning (STAML)
- **Geographical Focus:** National Capital Territory (NCT) of Delhi, India
- **Core Objective:** Develop a reproducible, scientifically verified spatial ML system to classify and analyze urban air quality patterns across Delhi using multi-source satellite observations, meteorological reanalysis, and land-use features, validated against ground-level monitoring stations.
- **Scientific Integrity Mandate:** Real satellite and atmospheric datasets from official providers must be used. When official datasets are pending acquisition or access-restricted, simulated or synthetic data must be explicitly labeled as such and never misrepresented as authentic satellite observations.

---

## 2. Research Paper Methodology Adaptation
This project adapts the core methodology from:
> *Alsubaie et al., "Air quality estimation using remote sensing and GIS-spatial technologies along Al-Shamal train pathway, Al-Qurayyat City in Saudi Arabia."*

### Adapted Principles
1. **Multi-Sensor Remote Sensing Integration:** Combining atmospheric column observations (TROPOMI) with aerosol optical depth (MODIS MAIAC AOD).
2. **GIS-Based Spatial Aggregation:** Harmonizing disparate spatial resolutions onto a unified Delhi geographic grid.
3. **Statistical & Correlation Analysis:** Evaluating relationships between satellite-derived proxies and surface observations before predictive modeling.
4. **Land-Cover Contextualization:** Using land-use/land-cover (vegetation, built-up fraction) as environmental covariates.

### Scientific Boundaries & Delhi Context
- The Saudi paper's empirical coefficients, desert baseline values, and localized results are **not** transferred to Delhi.
- Delhi presents unique complexities: extreme seasonal dynamics (winter temperature inversions, post-monsoon crop residue burning, monsoon cloud cover, and summer dust storms). All data, calibration, and models are collected and trained independently for Delhi.

---

## 3. Spatial & Temporal Boundaries

### 3.1 Geographical Domain (Delhi NCT)
- **Bounding Box (WGS84, EPSG:4326):**
  - Minimum Latitude: `28.40° N`
  - Maximum Latitude: `28.88° N`
  - Minimum Longitude: `76.84° E`
  - Maximum Longitude: `77.35° E`
- **Projected Coordinate Reference System (CRS):** `EPSG:32643` (WGS 84 / UTM Zone 43N) for precise metric area and distance calculations.
- **Grid Resolution vs Aspect Ratio:**
  - Nominal metric resolution: `1 km × 1 km`.
  - Nominal geographic resolution: `0.01° × 0.01°`.
  - At Delhi's latitude (~28.6°N), $1^\circ$ latitude $\approx 110.8\text{ km}$ ($0.01^\circ \approx 1.108\text{ km}$), whereas $1^\circ$ longitude $\approx 97.7\text{ km}$ ($0.01^\circ \approx 0.977\text{ km}$). A regular geographic grid is slightly non-square (~$1.108\text{ km} \times 0.977\text{ km}$). Metric UTM projection (EPSG:32643) should be used whenever exact isotropic square cells are required.

### 3.2 Temporal Window
- **Duration:** 1 Full Calendar Year (12 consecutive months: 2023-01-01 to 2023-12-31).
- **Scientific Rationale:** Delhi has 4 distinct meteorological seasons defined by the India Meteorological Department (IMD). In a single calendar year (2023), Winter consists of two separate segments (January–February and December):
  1. *Winter (Jan–Feb & Dec):* Severe smog, low boundary layer height, stagnant winds, temperature inversions.
  2. *Pre-Monsoon / Summer (Mar–May):* High temperatures, strong convective mixing, western dust events.
  3. *Monsoon (Jun–Sep):* Frequent cloud cover, wet scavenging/washout, clean air baseline.
  4. *Post-Monsoon (Oct–Nov):* Agricultural stubble burning plumes, declining planetary boundary layer height.

---

## 4. Multi-Source Dataset Inventory & Roles

| Dataset | Sensor / Platform | Primary Variables | Nominal Resolution | Operational Role | Provenance Classification |
|---|---|---|---|---|---|
| **Sentinel-5P** | TROPOMI / ESA | NO₂ (tropospheric column), qa_value, cloud_fraction | ~5.5 km × 3.5 km | Atmospheric pollutant column indicator | Satellite Observation (Copernicus CDSE) |
| **MODIS** | Terra & Aqua (MCD19A2 v061) | Aerosol Optical Depth (AOD at 0.47 µm & 0.55 µm), AOD_QA | 1 km (Daily) | Fine aerosol loading proxy | Satellite Observation (NASA Earthdata) |
| **MERRA-2** | Modern-Era Retrospective analysis (NASA GMAO) | Planetary Boundary Layer Height (PBLH), Temperature at 2m, Relative Humidity, U/V Wind Components | ~0.5° × 0.625° (~50 km) | Atmospheric mixing and transport covariates | Atmospheric Assimilation Reanalysis (NOT Satellite) |
| **Land Cover** | Landsat 8/9 / ESA WorldCover | NDVI, Built-up fraction, Water fraction, Bare soil fraction | 10 m - 30 m | Local surface emission & dispersion context | Surface Environmental Features |
| **Ground Stations** | CPCB / DPCC (CAAQMS) | Hourly/Daily surface PM2.5, PM10, NO₂, Station AQI | Point observations (39 stations) | Ground-truth reference for validation & supervised labels | Surface In-Situ Observations (CPCB) |
| **Delhi Boundary** | Survey of India / OpenStreetMap Nominatim | NCT Delhi Administrative Boundary Polygon | Vector Polygon (EPSG:4326) | Spatial domain boundary and clipping mask | Administrative Geography (OSM) |

> [!IMPORTANT]
> **Reanalysis vs Satellite Distinction:**
> MERRA-2 is a global atmospheric reanalysis model produced by NASA's Global Modeling and Assimilation Office (GMAO) combining assimilated observations with numerical weather prediction models. It is **not** an independent satellite sensor observation. It provides dynamic meteorological context (specifically PBLH and wind fields) necessary to interpret why identical satellite column densities yield vastly different surface concentrations in winter versus monsoon.

---

## 5. Spatial Unit & Grid Design Philosophy
- **Standard Master Grid:** A uniform regular grid across the Delhi NCT bounding box [28.40°N–28.88°N, 76.84°E–77.35°E].
- **Initial Target Resolution:** `1 km × 1 km` grid cells (~0.01° resolution).
- **Harmonization Strategy:**
  - MODIS MAIAC provides 1 km gridded data directly.
  - Sentinel-5P (~5.5 km × 3.5 km) will be resampled/regridded to this master grid using area-weighted conservative regridding.
  - MERRA-2 (~50 km) will be spatially bilinearly interpolated across the domain to provide continuous atmospheric boundary conditions.
  - High-resolution land cover (10m–30m) will be aggregated into the 1 km grid via zonal statistics.

---

## 6. Supervised ML Strategy & Class Thresholds
- **Primary Task:** Multi-class classification of urban air quality stress patterns.
- **Reference Ground Truth:** Central Pollution Control Board (CPCB) National Air Quality Index (NAQI) categories:
  - *Good:* [0 – 50]
  - *Satisfactory:* [51 – 100]
  - *Moderate:* [101 – 200]
  - *Poor:* [201 – 300]
  - *Very Poor:* [301 – 400]
  - *Severe:* [401 – 500+]
- **Anti-Fabrication Rule:** Synthetic labels or ungrounded interpolated labels will never be created. Only grid cells intersecting verified continuous ground stations will form the supervised benchmark.

---

## 7. Model Taxonomy & Leakage Prevention

### 7.1 Evaluated Algorithms
1. **Baseline Model:** Majority-class / Persistence / Linear baseline.
2. **Decision Tree:** Interpretable non-linear split baseline.
3. **Random Forest:** Ensemble bagging classifier for feature importance and non-linear interactions.
4. **Support Vector Machine (SVM):** Maximum-margin classifier with RBF kernel.

### 7.2 Data Splitting & Leakage Prevention
- **Spatial Leakage Prevention:** Spatial hold-out stations (testing models on geographical stations unseen during training).
- **Temporal Leakage Prevention:** Time-series block splitting (e.g., train on initial months, validate on subsequent periods, test across representative seasonal blocks) to prevent contiguous-day autocorrelation cheating.

---

## 8. Checkpoint 0 Pass Condition Verification
- [x] **Project Target:** Documented and established.
- [x] **Time Period:** 1 full annual cycle (2023) chosen to capture all 4 meteorological regimes.
- [x] **Grid Architecture:** 1 km regular target grid proposed with clear regridding and projection rationale.
- [x] **Data Sources:** 5 independent sources specified with explicit operational roles and authentic provenance standards.
- [x] **Integrity Commitment:** Grid size, seasonal intervals, and class thresholds documented with complete transparency regarding real vs synthetic data.
