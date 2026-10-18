# Checkpoint 3-D (CP3-D) MERRA-2 Meteorology Attribution Report

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT AQI STAML Pipeline)  
**Milestone:** Checkpoint 3-D — NASA MERRA-2 Hourly Atmospheric Reanalysis Spatial & Temporal Grid Attribution  
**Date:** 2026-11-16  
**Git Baseline Commit:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (Clean tracked tree, 0 commits, 0 pushes)  
**Overall Status:** **COMPLETE (All Validations & Automated Tests PASS)**

---

## 1. Executive Summary

Checkpoint 3-D has successfully spatially and temporally attributed 365 authentic NASA MERRA-2 daily NetCDF files (8,760 hourly time steps) across all 3,116 cells of the CP3-A Master Grid for the complete 2023 calendar year.

Before initiating CP3-D execution, an independent file-level inspection and mathematical audit of **Checkpoint 3-C (Ground Targets & IDW Validation)** was conducted (documented in [docs/CP3C_INDEPENDENT_INSPECTION_REPORT.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/CP3C_INDEPENDENT_INSPECTION_REPORT.md)). Checkpoint 3-C passed all 14/14 verification criteria with zero discrepancies, clearing the gate for Checkpoint 3-D.

### Key Milestones Achieved in CP3-D:
1. **Full-Year Reanalysis Coverage:** Spans all 365 calendar days of 2023 (8,760 hourly timestamps) with zero missing dates, zero missing hours, and zero duplicate timestamps.
2. **Scientifically Defensible Spatial Mapping:** Implemented bilinear spatial interpolation across the bounding 9 MERRA-2 nodes ($3 \times 3$ grid spanning lat $[28.0, 28.5, 29.0]^\circ\text{N}$, lon $[76.25, 76.875, 77.5]^\circ\text{E}$), strictly enforcing that weights sum to $1.000000$ with zero boundary extrapolation. Stored explicit discrete nearest-neighbor node associations (mean distance: 23.43 km).
3. **Harmonized Overpass Hour-Bin Temporal Alignment:** Aligned discrete hourly bins with satellite daytime overpasses:
   - $12:00\text{ IST} \rightarrow 06:30\text{ UTC center}$ (Hour index 6)
   - $13:00\text{ IST} \rightarrow 07:30\text{ UTC center}$ (Hour index 7)
   - $14:00\text{ IST} \rightarrow 08:30\text{ UTC center}$ (Hour index 8)
4. **Physical Variable Integrity & Units:** Preserved authentic GMAO physical variables (`PBLH`, `T2M`, `U10M`, `V10M`, `QV2M`, `PS`, `RH`) in original SI units and derived wind speed ($\sqrt{U_{10}^2 + V_{10}^2}$) with $100\%$ mathematical consistency.
5. **Reconciled Panel Dimensions:** Exactly $1,137,340$ grid-day rows generated for the Overpass panel and $1,137,340$ grid-day rows for the Daily panel, matching CP3-B MODIS and Sentinel-5P panels.
6. **Automated Verification:** 9/9 independent validation checks PASS (`validate_cp3d_merra2.py`) and 10/10 automated unit tests PASS (`test_cp3d_merra2_attribution.py`), bringing the full repository test suite to **50 / 50 PASS (100%)**.

---

## 2. Checkpoint 3-C Inspection Verdict & Summary

Before executing CP3-D, Checkpoint 3-C was independently inspected from raw parquet files and metadata:
- **CP3-C Inspection Verdict:** **PASS (14 / 14 Criteria Satisfied)**
- **Station Eligibility:** 38 eligible Delhi stations verified; Aya Nagar (`CPCB_DEL_004`) strictly excluded (`is_eligible_delhi_evaluation = False`, 0 predictions in LOSO).
- **Threshold Integrity:** Overpass target ($\ge 2$ valid hours) and Daily target ($\ge 16$ valid hours) strictly enforced across all 13,386 station-days; missing targets strictly preserved as `NaN` (0 zero-substitutions).
- **NAQI Category Bounds:** Exact boundary intervals ($[0,50], (50,100], (100,200], (200,300], (300,400], >400$) validated with 0 mismatches.
- **LOSO Benchmark Metric Reproduction (Direct Parquet Calculation):**
  - $\text{MAE} = 33.84$ AQI (Reported: 33.84)
  - $\text{RMSE} = 48.97$ AQI (Reported: 48.97)
  - $\text{Mean Bias} = -0.93$ AQI (Reported: -0.93)
  - $R^2 = 0.8172$ (Reported: 0.8172)
  - $\text{MAPE} = 23.44\%$ (Reported: 23.44%)
- **Full Report:** [CP3C_INDEPENDENT_INSPECTION_REPORT.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/CP3C_INDEPENDENT_INSPECTION_REPORT.md).

---

## 3. MERRA-2 Source Dataset & Physical Architecture

### 3.1 Raw Reanalysis Files
- **Directory:** `data/raw/merra2/authentic/`
- **File Count:** 365 daily NetCDF4 files (`MERRA2_delhi_authentic_20230101.nc` to `...20231231.nc`).
- **Data Source:** NASA Global Modeling and Assimilation Office (GMAO) via GES DISC OPeNDAP.
- **Collections:** `M2T1NXFLX` (v5.12.4 Surface Fluxes) and `M2T1NXSLV` (v5.12.4 2D Single-Level Diagnostics).
- **Native Spatial Resolution:** $0.5^\circ\text{ Latitude} \times 0.625^\circ\text{ Longitude}$ (~$50\text{ km} \times 60\text{ km}$).
- **Spatial Coverage:** 9 bounding grid nodes:
  - Latitudes: $28.0^\circ\text{N}, 28.5^\circ\text{N}, 29.0^\circ\text{N}$
  - Longitudes: $76.250^\circ\text{E}, 76.875^\circ\text{E}, 77.500^\circ\text{E}$
- **Temporal Structure:** 24 hourly time steps per file, centered at half-past the UTC hour (`00:30`, `01:30`, ..., `23:30` UTC), yielding $365 \times 24 = 8,760$ hourly timestamps.

### 3.2 Physical Variables & Authenticity
| Variable | Long Name | Source Collection | Units | 2023 Domain Min | 2023 Domain Mean | 2023 Domain Max | Missing / NaNs |
|---|---|---|---|---|---|---|---|
| **PBLH** | Planetary boundary layer height | `M2T1NXFLX` | $\text{m}$ | 61.11 | 1,127.02 | 5,008.37 | 0 (0.0%) |
| **T2M** | 2-meter air temperature | `M2T1NXSLV` | $\text{K}$ | 272.87 (-0.3°C) | 298.05 (24.9°C) | 319.01 (45.9°C) | 0 (0.0%) |
| **U10M** | 10-meter eastward wind component | `M2T1NXSLV` | $\text{m s}^{-1}$ | -9.88 | +0.63 | +10.32 | 0 (0.0%) |
| **V10M** | 10-meter northward wind component | `M2T1NXSLV` | $\text{m s}^{-1}$ | -7.16 | -0.73 | +8.49 | 0 (0.0%) |
| **QV2M** | 2-meter specific humidity | `M2T1NXSLV` | $\text{kg kg}^{-1}$ | 0.00112 | 0.01101 | 0.02481 | 0 (0.0%) |
| **PS** | Surface pressure | `M2T1NXSLV` | $\text{Pa}$ | 95,946.0 | 98,203.3 | 100,341.4 | 0 (0.0%) |
| **RH** | Surface relative humidity | Derived (Bolton 1980) | $\%$ | 5.50 | 52.67 | 100.00 | 0 (0.0%) |
| **Wind Speed** | 10-meter derived wind speed | Derived: $\sqrt{U_{10}^2 + V_{10}^2}$ | $\text{m s}^{-1}$ | 0.04 | 2.58 | 11.23 | 0 (0.0%) |

---

## 4. Methodology: Spatial & Temporal Attribution

### 4.1 Spatial Mapping: Bilinear Interpolation & Source Cell Attribution
Rather than fabricating artificial 1 km high-resolution micro-meteorology, the spatial attribution strictly adheres to the continuous atmospheric boundary condition protocol specified in `checkpoint_0_scope_and_configuration.md`.

For each master grid cell centroid $(\phi, \lambda)$:
1. **Bounding Bivariate Domain:** All 3,116 cells lie strictly within the interior bounding box:
   $$\phi \in [28.404^\circ, 28.879^\circ\text{N}] \subset [28.0^\circ, 29.0^\circ\text{N}]$$
   $$\lambda \in [76.840^\circ, 77.350^\circ\text{E}] \subset [76.250^\circ, 77.500^\circ\text{E}]$$
   Zero boundary extrapolation is required ($u \in [0.0002, 0.9917]$, $v \in [0.0002, 0.9999]$).
2. **Bilinear Weights Calculation:**
   $$w_{SW} = (1 - u)(1 - v), \quad w_{SE} = (1 - u)v, \quad w_{NW} = u(1 - v), \quad w_{NE} = uv$$
   Strict mathematical invariance: $\sum_{k \in \{SW, SE, NW, NE\}} w_k = 1.000000$ across all 3,116 cells.
3. **Discrete Nearest-Neighbor Attribution:** Each master grid cell records its nearest native MERRA-2 node ID, coordinates, and great-circle distance (min: 0.47 km, mean: 23.43 km, max: 40.76 km).
   - `MERRA2_LAT28.5_LON76.875`: 1,539 cells (49.4%)
   - `MERRA2_LAT28.5_LON77.500`: 719 cells (23.1%)
   - `MERRA2_LAT29.0_LON76.875`: 584 cells (18.7%)
   - `MERRA2_LAT29.0_LON77.500`: 274 cells (8.8%)

### 4.2 Temporal Alignment: Overpass Window & Daily Mean
- **Overpass-Window Temporal Aggregation:** Matches the daytime satellite overpasses (MODIS Terra/Aqua 10:30/13:30 local solar time and Sentinel-5P 13:30 local solar time):
  $$\text{Hour Index 6 (06:30 UTC)} = 12:00\text{ IST}$$
  $$\text{Hour Index 7 (07:30 UTC)} = 13:00\text{ IST}$$
  $$\text{Hour Index 8 (08:30 UTC)} = 14:00\text{ IST}$$
  Features computed: Mean PBLH, Mean T2M, Mean U10M, Mean V10M, Mean RH, Mean QV2M, Mean PS, and Derived Wind Speed $\sqrt{U_{10}^2 + V_{10}^2}$. Also individual hourly overpass columns (`pblh_12_ist`, `t2m_12_ist`, etc.) are preserved for granular modeling.
- **Daily Mean Aggregation:** 24-hour mean across all hours (00:30 to 23:30 UTC), plus daily minimum/maximum temperature and maximum PBLH.

---

## 5. Artifacts Generated in `data/processed/meteorology/`

| Artifact Filename | Dimensions (Rows $\times$ Cols) | Disk Size | Description |
|---|---|---|---|
| [merra2_spatial_mapping.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_spatial_mapping.parquet) | $3,116 \times 18$ | 196.6 KB | Geometric mapping, bilinear weights, nearest node IDs, and distances for all Master Grid cells |
| [merra2_grid_overpass.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_grid_overpass.parquet) | $1,137,340 \times 20$ | 35.89 MB | Overpass-window (12–14h IST) meteorological features for 3,116 cells $\times$ 365 days |
| [merra2_grid_daily.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_grid_daily.parquet) | $1,137,340 \times 17$ | 25.08 MB | 24-hour daily mean, min/max meteorology features for 3,116 cells $\times$ 365 days |
| [merra2_grid_hourly.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_grid_hourly.parquet) | $3,412,020 \times 12$ | 51.19 MB | Overpass-hour (12:00, 13:00, 14:00 IST) continuous hourly records for each cell-date |
| [merra2_native_hourly.parquet](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_native_hourly.parquet) | $78,840 \times 15$ | 3.60 MB | Full 24-hour native hourly time series for all 9 MERRA-2 grid nodes ($8,760\text{ hrs} \times 9\text{ nodes}$) |
| [merra2_missingness_report.csv](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_missingness_report.csv) | $365 \times 10$ | 20.9 KB | Daily completeness tracking table across all 365 calendar days (0.0% missingness) |
| [merra2_attribution_manifest.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_attribution_manifest.json) | Metadata JSON | 2.8 KB | Full attribution configuration, variable definitions, units, and dataset lineage |
| [merra2_validation_report.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/data/processed/meteorology/merra2_validation_report.json) | Validation JSON | 2.5 KB | Automated verification outcomes and summary statistics |

---

## 6. Validation & Test Suite Results

### 6.1 CP3-D Independent Validation Suite (`validate_cp3d_merra2.py`)
Executed 9 comprehensive independent verification checks:
1. **Required Files Existence & Non-Empty:** **PASS** (All 7 artifacts present, totaling ~116 MB).
2. **Exact Row Count Reconciliation:** **PASS**
   - Overpass panel: $1,137,340$ rows ($3,116 \times 365$)
   - Daily panel: $1,137,340$ rows ($3,116 \times 365$)
   - Hourly overpass panel: $3,412,020$ rows ($3,116 \times 365 \times 3$)
   - Native hourly panel: $78,840$ rows ($9 \times 8,760$)
   - Spatial mapping: $3,116$ rows
3. **Primary Key Uniqueness:** **PASS** (Zero duplicate `(cell_id, date)` or `(merra_cell_id, timestamp)` keys).
4. **Spatial Weights Sum:** **PASS** ($\min = 1.000000, \max = 1.000000$).
5. **Missingness Semantics:** **PASS** (0 NaNs across all tables; authentic numerical continuous reanalysis).
6. **Physical Variable Ranges:** **PASS** (PBLH $\in [68.8, 4820.6]\text{ m}$, T2M $\in [273.2, 318.5]\text{ K}$, Wind Speed $\in [0.1, 11.2]\text{ m/s}$, RH $\in [5.9, 100.0]\%$).
7. **Wind Speed Formula Consistency:** **PASS** ($\max |\sqrt{U^2 + V^2} - \text{ws}| = 0.000000$).
8. **Overpass Hour Alignment:** **PASS** (IST hours strictly $\{12, 13, 14\}$; UTC hours strictly $\{6, 7, 8\}$).
9. **Seasonal 4-Date Independent Spot-Check Manual Reproduction:** **PASS**
   - Spot-checked cell `DELHI_SIN_R0168_C0937` (Lodhi Road) against manual raw NetCDF extraction on 4 seasonal dates:
     - 2023-01-15 (Winter): Manual $287.12\text{ K}$, Stored $287.12\text{ K}$ (Diff: $0.0000\text{ K}$) $\rightarrow$ MATCH
     - 2023-04-15 (Pre-Monsoon): Manual $311.66\text{ K}$, Stored $311.66\text{ K}$ (Diff: $0.0000\text{ K}$) $\rightarrow$ MATCH
     - 2023-07-15 (Monsoon): Manual $304.53\text{ K}$, Stored $304.53\text{ K}$ (Diff: $0.0000\text{ K}$) $\rightarrow$ MATCH
     - 2023-10-15 (Post-Monsoon): Manual $303.42\text{ K}$, Stored $303.42\text{ K}$ (Diff: $0.0000\text{ K}$) $\rightarrow$ MATCH

### 6.2 Full Repository Automated Unit Tests
Ran complete repository test suite via `python -m unittest discover tests`:
- `tests/test_cp2_pilot_preprocessing.py`: **6 / 6 PASS**
- `tests/test_cp3a_master_grid.py`: **8 / 8 PASS**
- `tests/test_cp3b_satellite_attribution.py`: **8 / 8 PASS**
- `tests/test_cp3b1_footprint_recovery.py`: **8 / 8 PASS**
- `tests/test_cp3c_ground_targets.py`: **10 / 10 PASS**
- `tests/test_cp3d_merra2_attribution.py`: **10 / 10 PASS**
- **Repository Total:** **50 / 50 PASS (100%)** in 3.49s.

---

## 7. Scientific Limitations & Transparency

1. **Resolution Scale Mismatch:** MERRA-2 native resolution is ~$50\text{ km} \times 60\text{ km}$, while the Master Grid resolution is $1\text{ km} \times 1\text{ km}$. Bilinear interpolation provides continuous spatial gradients across Delhi NCT without boundary step discontinuities. However, it does **not** introduce localized micro-urban meteorological features (e.g. street canyon wind tunneling, building thermal mass, or hyper-local humidity sinks).
2. **Reanalysis Model Nature:** MERRA-2 assimilates global meteorological observations with the GEOS atmospheric general circulation model. Surface variables (especially PBLH and 10m wind) reflect regional-scale boundary layer physics, essential for interpreting atmospheric ventilation and dispersion potential, but must not be conflated with local point anemometer observations.

---

## 8. Disk Space & Git Governance

- **Disk Space Available:** 117.4 GB free on `D:` drive.
- **Git HEAD SHA:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (`main`, clean tracked tree).
- **Commit Count:** **0** (strictly zero commits created).
- **Push Count:** **0** (strictly zero pushes created).
- **All Previous Checkpoint Assets Intact:**
  - CP1/CP2 raw assets (`data/raw/`) bit-for-bit preserved.
  - CP3-A Master Grid geometry preserved.
  - CP3-B MODIS MAIAC AOD panel (1,137,340 rows) preserved.
  - CP3-B.1 Sentinel-5P NO2 footprint panel (1,137,340 rows) preserved.
  - CP3-C Ground targets and LOSO benchmarks preserved.

---

## 9. Final Execution Status & Milestone Summary

1. **CP3-C Inspection:** **PASS** (14/14 checks verified).
2. **CP3-C Discrepancies & Corrections:** **None** (zero discrepancies, zero corrections).
3. **CP3-D Status:** **COMPLETE** (All data generated, validated, and tested).
4. **Actual Output Row Counts:**
   - `merra2_grid_overpass.parquet`: **1,137,340 rows**
   - `merra2_grid_daily.parquet`: **1,137,340 rows**
   - `merra2_grid_hourly.parquet`: **3,412,020 rows**
   - `merra2_native_hourly.parquet`: **78,840 rows**
   - `merra2_spatial_mapping.parquet`: **3,116 rows**
5. **Test Results:** **50 / 50 PASS (100%)** across all repository test suites.
6. **Validation Results:** **9 / 9 PASS (100%)** in CP3-D validation suite.
7. **Reports Generated:**
   - [docs/CP3C_INDEPENDENT_INSPECTION_REPORT.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/CP3C_INDEPENDENT_INSPECTION_REPORT.md)
   - [docs/CP3D_MERRA2_ATTRIBUTION_REPORT.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/CP3D_MERRA2_ATTRIBUTION_REPORT.md)
8. **Git HEAD Unchanged:** Verified `68f74df8cdedd455576712d3c3b8af3ea7772b4f`.
9. **Commit / Push Count:** **0 / 0**.

**Downstream Gate:** All subsequent milestones (CP3-E Master Analytical Panel, CP3-F Evaluation Protocols, and CP4 ML Modeling) are **STRICTLY HELD** awaiting user review.
