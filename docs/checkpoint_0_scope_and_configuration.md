# Checkpoint 0: Project Scope, Scientific Architecture, and System Configuration

## 1. Project Identity & Objective
- **Project Title:** Urban Air Quality Pattern Classifier
- **Domain:** Spatial Statistics, Remote Sensing, GIS, and Machine Learning (STAML)
- **Geographical Focus:** National Capital Territory (NCT) of Delhi, India
- **Core Objective:** Develop a reproducible, scientifically verified spatial ML system to classify and analyze urban air quality patterns across Delhi using multi-source satellite observations, meteorological reanalysis, and land-use features, validated against ground-level monitoring stations.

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
  - Minimum Latitude: `28.40Â° N`
  - Maximum Latitude: `28.88Â° N`
  - Minimum Longitude: `76.84Â° E`
  - Maximum Longitude: `77.35Â° E`
- **Projected Coordinate Reference System (CRS):** `EPSG:32643` (WGS 84 / UTM Zone 43N) for precise metric area and distance calculations.

### 3.2 Temporal Window
- **Duration:** 1 Full Calendar Year (12 consecutive months: 2023-01-01 to 2023-12-31).
- **Scientific Rationale:** Delhi has 4 distinct meteorological seasons. A full 1-year timeline ensures the model captures:
  1. *Winter (Decâ€“Feb):* Severe smog, low boundary layer height, stagnant winds.
  2. *Pre-Monsoon / Summer (Marâ€“May):* High temperatures, convective mixing, western dust events.
  3. *Monsoon (Junâ€“Sep):* Cloud cover, wet scavenging/washout, clean air baseline.
  4. *Post-Monsoon (Octâ€“Nov):* Agricultural stubble burning plumes, declining boundary layer.

---

## 4. Multi-Source Dataset Inventory

| Dataset | Sensor / Platform | Primary Variables | Nominal Resolution | Project Role |
|---|---|---|---|---|
| **Sentinel-5P** | TROPOMI / ESA | NOâ‚‚ (tropospheric column), SOâ‚‚, CO | ~5.5 km Ã— 3.5 km | Atmospheric pollutant column indicators |
| **MODIS** | Terra & Aqua (MCD19A2) | Aerosol Optical Depth (AOD at 0.47 Âµm & 0.55 Âµm) | 1 km (Daily) | Fine aerosol loading proxy |
| **MERRA-2** | Modern-Era Retrospective analysis (NASA GMAO) | Planetary Boundary Layer Height (PBLH), Temperature at 2m, Relative Humidity, U/V Wind Components | ~0.5Â° Ã— 0.625Â° (~50 km) | Atmospheric mixing and transport covariates |
| **Land Cover** | Landsat 8/9 / ESA WorldCover | NDVI, Normalized Difference Built-up Index (NDBI), Built-up % | 10 m - 30 m | Local surface emission & dispersion context |
| **Ground Stations** | CPCB / DPCC (CAAQMS) via OpenAQ / CPCB Portal | Surface PM2.5, PM10, NOâ‚‚, Station AQI | Point observations (Hourly / Daily) | Ground-truth reference for validation & supervised labels |

---

## 5. Spatial Unit & Grid Design Philosophy
- **Standard Master Grid:** A uniform regular grid across the Delhi NCT bounding box.
- **Initial Target Resolution:** `1 km Ã— 1 km` grid cells (~0.01Â° resolution).
- **Scientific Justification Protocol:**
  - MODIS MAIAC provides 1 km resolution directly.
  - Sentinel-5P (~5.5 Ã— 3.5 km) will be resampled/regridded to this master grid using area-weighted conservative regridding.
  - High-resolution land cover (30m) will be aggregated into the 1 km grid via zonal statistics (mean NDVI, fraction of built-up area).
  - *No arbitrary resolution will be assumed final until raw data coverage and pixel footprints are inspected in Checkpoint 1 & 2.*

---

## 6. Supervised ML Strategy & Class Thresholds
- **Primary Task:** Multi-class classification of urban air quality stress patterns.
- **Reference Ground Truth:** Central Pollution Control Board (CPCB) National Air Quality Index (NAQI) categories:
  - *Good / Satisfactory:* [0 â€“ 100]
  - *Moderate:* [101 â€“ 200]
  - *Poor:* [201 â€“ 300]
  - *Very Poor:* [301 â€“ 400]
  - *Severe:* [401 â€“ 500+]
- **Alternative / Binary fallback:** If class frequencies show severe sparsity in cleaner classes during winter, a grouped 3-tier scheme (*Clean/Moderate*, *Poor/Very Poor*, *Severe*) will be evaluated based on empirical distribution.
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
- [x] **Grid Architecture:** 1 km regular target grid proposed with clear regridding rationale.
- [x] **Data Sources:** 5 independent sources specified with exact operational roles.
- [x] **Integrity Commitment:** Grid size and class thresholds documented with explicit commitment to empirical justification after data inspection.
