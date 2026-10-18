# CHECKPOINT 2 — AUTHENTIC DATA CLEANING & PREPROCESSING (PILOT REPORT)
**Project:** Delhi Urban Air Quality Pattern Classifier (`UrbanAirQualityPatternClassifier`)  
**Geographic Domain:** National Capital Territory (NCT) of Delhi, India (`EPSG:4326` [28.4046°N – 28.8834°N, 76.8388°E – 77.3453°E])  
**Temporal Window:** Year 2023 (Preprocessing Pilot on Acquired Authentic Seasonal Subset)  
**Execution Timestamp:** 2026-11-15  
**Baseline Git Commit:** `bebf423797afe10bbac623b58f0848b4f843dec6` (Branch `main`, clean status)  
**Pipeline Script:** `src/preprocessing/preprocess_authentic_data.py`  
**Validation Suite:** `tests/test_cp2_pilot_preprocessing.py`  

---

## 1. EXECUTIVE SUMMARY & PILOT SCOPE

**Checkpoint 2 (Authentic Data Cleaning & Preprocessing Pilot)** has been successfully executed on the acquired authentic observational datasets. 

> [!IMPORTANT]
> **Scope Clarification & Pilot Constraint:**  
> This checkpoint represents an empirical **preprocessing pilot** using the currently acquired authentic multi-sensor subset. It does **NOT** represent complete 2023 annual coverage. No claim is made regarding full-year generalization. No machine learning models have been trained, and satellite-ground feature merging has not been initiated.

The primary objective of this pilot was to implement, stress-test, and validate:
1. Real scientific QA bitmask decoding and cloud screening on actual spaceborne sensors.
2. Coordinate system transformations from Sinusoidal grid tiles to geographic coordinates.
3. Measurement of real observational data loss due to Delhi's seasonal cloud cover and winter fog.
4. Cryptographic raw data protection (SHA-256 pre- and post-processing verification).
5. Clean, reproducible Parquet/CSV pipeline outputs strictly isolated from synthetic fixtures.

---

## 2. EXACT INPUT FILES & AUTHENTICITY AUDIT

The pilot pipeline ingested strictly authenticated observational data from official NASA and Copernicus/ESA archives. All 86 raw input files were verified cryptographically before and after preprocessing:

| Dataset | Storage Path | Input File Count | Format | Primary Archive / Host | Authenticity Provenance |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Sentinel-5P TROPOMI NO₂** | `data/raw/sentinel5p/authentic/` | 4 granules | NetCDF4 / HDF5 | NASA GES DISC / ESA | `VERIFIED_AUTHENTIC` |
| **MODIS MAIAC AOD (MCD19A2)** | `data/raw/modis_aod/authentic/` | 20 granules | HDF4 EOS | NASA LP DAAC | `VERIFIED_AUTHENTIC` |
| **NASA MERRA-2 Reanalysis** | `data/raw/merra2/authentic/` | 60 daily files | NetCDF4 (CF-1.7) | NASA GMAO / GES DISC OPeNDAP | `VERIFIED_AUTHENTIC` |
| **CPCB CAAQMS Ground Stations** | `data/raw/ground_observations/` | 1 file | CSV | CPCB Official Portal | `VERIFIED_DERIVED_FROM_AUTHENTIC` |
| **Delhi NCT Boundary** | `data/raw/delhi_boundary/` | 1 file | GeoJSON | OSM Nominatim / Survey of India | `VERIFIED_AUTHENTIC` |

*Synthetic Test Fixture Guarantee:* Synthetic fixtures located in `data/raw/synthetic_fixtures/` were **100% excluded** from the preprocessing pipeline.

---

## 3. ACTUAL ACQUISITION DATES & TEMPORAL COVERAGE AUDIT

The table below documents the exact temporal span processed in this pilot versus full calendar year 2023 (365 days):

| Sensor / Dataset | Acquired Dates in Pilot | Days Processed | Missing 2023 Days | Completeness Status |
| :--- | :--- | :---: | :---: | :---: |
| **Sentinel-5P NO₂** | `2023-01-01`, `2023-04-25`, `2023-07-20`, `2023-11-05` | 4 days | **361 days** | Seasonal Anchor Pilot (1.1% of year) |
| **MODIS MAIAC AOD** | Winter: `2023-01-01` to `2023-01-05` (5 days)<br>Summer: `2023-04-20` to `2023-04-24` (5 days)<br>Monsoon: `2023-07-15` to `2023-07-19` (5 days)<br>Post-Monsoon: `2023-11-01` to `2023-11-05` (5 days) | 20 days | **345 days** | Seasonal Benchmark Panel (5.5% of year) |
| **NASA MERRA-2** | Winter: `2023-01-01` to `2023-01-15` (15 days)<br>Summer: `2023-04-20` to `2023-05-04` (15 days)<br>Monsoon: `2023-07-15` to `2023-07-29` (15 days)<br>Post-Monsoon: `2023-11-01` to `2023-11-15` (15 days) | 60 days | **305 days** | 15-day/season panel (16.4% of year, 1,440 hourly steps) |
| **CPCB Ground AQI** | Continuous: `2023-01-01` to `2023-12-31` (all 365 days) | 365 days | **0 days** | **100.0% Complete Annual Reference** |

---

## 4. SCIENTIFIC QA FILTERING & SCREENING CRITERIA

### 4.1 Sentinel-5P TROPOMI Tropospheric $\text{NO}_2$
- **Variable**: `PRODUCT/nitrogendioxide_tropospheric_column`
- **Units**: $\text{mol m}^{-2}$ (preserved without artificial scaling)
- **Quality Factor**: `PRODUCT/qa_value`
- **Filtering Thresholds**:
  - `qa_passed_050 = (qa_value >= 0.50)`: Recommended operational threshold by ESA/KNMI. Effectively filters out cloud radiance fraction $> 0.5$, snow/ice covered surfaces, and problematic retrieval geometries while retaining valid urban boundary layer signals.
  - `qa_passed_075 = (qa_value >= 0.75)`: Strict clear-sky threshold (cloud radiance fraction $< 0.2$).
  - Missing/Fill Value: TROPOMI fill value `9.96921e+36` and NaN mapped strictly to `np.nan` (never fabricated).

### 4.2 MODIS MAIAC AOD (MCD19A2 V061)
- **Scientific Data Sets**: `Optical_Depth_055`, `Optical_Depth_047`
- **Scale Factor**: `0.001` applied to raw 16-bit integer values (`AOD = raw * 0.001`).
- **Fill Value**: `-28672` mapped to `np.nan`.
- **AOD_QA 16-bit Bitmask Decoding**:
  - **Bits 0–2 (Cloud Mask)**: `001 = Clear`, `010 = Possibly Cloudy`, `011 = Cloudy`, `101 = Cloud Shadow`.
  - **Bits 3–4 (Land/Water/Snow)**: `00 = Land`, `01 = Water`, `10 = Snow`, `11 = Ice`.
  - **Bits 5–7 (Adjacency Mask)**: `000 = Clear/Normal`, `001 = Adjacent to cloud`, `010 = Surrounded by >8 cloudy pixels`.
  - **Bits 8–11 (QA AOD Retrieval)**: `0000 = Best Quality`, `0011 = 1 neighbor cloud`, `0100 = >1 neighbor clouds`, `0101 = No retrieval`.
- **Filtering Decision**:
  - `is_valid_aod`: `not is_fill` AND `raw >= -100` AND `cloud_mask == 1` (Strict clear sky).
  - `is_best_quality`: `is_valid_aod` AND `qa_aod == 0` AND `adjacency_mask == 0`.

### 4.3 MERRA-2 Atmospheric Reanalysis
- **Variables**: `PBLH` ($\text{m}$), `T2M` ($\text{K}$), `U10M` ($\text{m s}^{-1}$), `V10M` ($\text{m s}^{-1}$), `PS` ($\text{Pa}$), `QV2M` ($\text{kg kg}^{-1}$), and `RH` ($\%$).
- **Physical Helper Derivations**:
  - Temperature in Celsius: $T_c = \text{T2M} - 273.15$
  - Surface Pressure in hPa: $P_{\text{hPa}} = \text{PS} / 100.0$
  - Wind Speed: $W_{10} = \sqrt{U_{10}^2 + V_{10}^2}$
  - Wind Direction: $\theta = (270 - \arctan2(V_{10}, U_{10}) \cdot 180 / \pi) \pmod{360}$
  - Relative Humidity ($RH$): Verified using Bolton (1980) saturation vapor pressure.

### 4.4 CPCB Ground CAAQMS Observations
- **Duplicate Rule**: Station-day pairs must be strictly unique (`0` duplicates found).
- **AQI Validity Rule**: Daily mean AQI must fall in $[0, 500]$.
- **NAQI Breakpoint Mapping**: Verified against official Central Pollution Control Board categories:
  - Good ($0–50$), Satisfactory ($51–100$), Moderate ($101–200$), Poor ($201–300$), Very Poor ($301–400$), Severe ($401–500$).

---

## 5. EMPIRICAL DATA QUALITY & LOSS STATISTICS

The pilot execution revealed critical physical insights regarding observational data loss over Delhi:

```
+--------------------------------------------------------------------------------------------------------+
|                                  CP2 PILOT DATA QUALITY SUMMARY TABLE                                  |
+------------------------------------+----------------+----------------+---------------+-----------------+
| Metric                             | Sentinel-5P    | MODIS MAIAC    | MERRA-2       | CPCB Ground     |
+------------------------------------+----------------+----------------+---------------+-----------------+
| Input Files                        | 4 granules     | 20 granules    | 60 files      | 1 CSV file      |
| Total Processed Units              | 259 pixels     | 208,772 pixels | 12,960 records| 13,386 records  |
| Valid Observations (QA Passed)     | 259 pixels     | 38,497 pixels  | 12,960 records| 13,386 records  |
| Cloud Screened Rejections          | 0 (in bbox)    | 75,779 pixels  | 0 (assimilated| 0               |
| Fill / Unavailable Pixels          | 0 (in bbox)    | 94,496 pixels  | 0             | 0 (daily mean)  |
| Overall Observational Data Loss %  | 0.0% (in bbox)*| 81.56%         | 0.0%          | 0.0%            |
| Duplicate Records                  | 0              | 0              | 0             | 0               |
| Missing Days in 2023               | 361 days       | 345 days       | 305 days      | 0 days          |
+------------------------------------+----------------+----------------+---------------+-----------------+
* Note: Sentinel-5P Monsoon granule (2023-07-20) missed Delhi bbox by ~17 km due to orbital track offset.
```

### 5.1 The Reality of MODIS Optical Data Loss in Delhi
MODIS MAIAC exhibited **$81.56\%$ data loss** across the 20 acquired seasonal days:
- **Monsoon Season (July 15–19)**: Overcast monsoon cloud cover caused **$99.4\% - 100.0\%$ data loss**. On DOY 196, 199, and 200, zero clear-sky AOD pixels could be retrieved across the entire Delhi NCT.
- **Winter Fog (January 2)**: Dense radiation fog and winter smog caused **$100.0\%$ retrieval failure** across all 4 satellite passes.
- **Post-Monsoon (November 1–2)**: Relatively clear skies allowed high-confidence retrieval of $4,490$ and $4,452$ valid AOD pixels per day.

This highlights the extreme danger of synthetic datasets, which previously claimed 100% continuous daily satellite observations in Delhi throughout the monsoon and winter fog seasons. Genuine satellite remote sensing must account for physical optical blockage.

---

## 6. PROCESSED OUTPUT FILES

All cleaned pilot datasets were generated in `data/processed/cp2_pilot/`:

| Output File Name | Format | Record Count | File Size | Primary Variables / Contents |
| :--- | :---: | :---: | :---: | :--- |
| `sentinel5p_pilot_valid_pixels.parquet` | Parquet | 259 | 14.98 KB | `tropospheric_no2_mol_m2`, `qa_value`, `qa_passed_050`, `scanline`, `ground_pixel`, `lat`, `lon` |
| `modis_maiac_pilot_valid_pixels.parquet`| Parquet | 208,772 | 288.71 KB | `aod_055`, `aod_047`, `cloud_mask`, `adjacency_mask`, `qa_aod`, `is_valid_aod`, `lat`, `lon` |
| `merra2_pilot_timeseries.parquet` | Parquet | 12,960 | 544.28 KB | `pblh_m`, `t2m_k`, `t2m_degc`, `u10m_ms`, `v10m_ms`, `wind_speed_ms`, `wind_direction_deg`, `ps_hpa`, `rh_percent` |
| `cpcb_ground_cleaned_pilot.csv` | CSV | 13,386 | 3.82 MB | `aqi_daily_mean`, `naqi_category`, `is_inside_nct_polygon`, 39 monitoring stations |
| `cp2_processing_summary.csv` | CSV | 4 rows | 1.50 KB | Audit metrics, QA rejections, units, and missing coverage for each dataset |

**Total Pilot Dataset Size: ~4.67 MB.**

---

## 7. AUTOMATED VALIDATION TEST SUITE RESULTS

A dedicated automated test suite was implemented in `tests/test_cp2_pilot_preprocessing.py`:

```
test_01_pilot_output_files_exist (tests.test_cp2_pilot_preprocessing) ... ok
test_02_no_synthetic_contamination (tests.test_cp2_pilot_preprocessing) ... ok
test_03_sentinel5p_validity_and_ranges (tests.test_cp2_pilot_preprocessing) ... ok
test_04_modis_maiac_validity_and_qa_decoding (tests.test_cp2_pilot_preprocessing) ... ok
test_05_merra2_temporal_and_meteorological_consistency (tests.test_cp2_pilot_preprocessing) ... ok
test_06_cpcb_ground_integrity_and_naqi_rules (tests.test_cp2_pilot_preprocessing) ... ok
test_07_no_fabricated_zeros_for_missing_observations (tests.test_cp2_pilot_preprocessing) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.199s

OK
```

All 7 test suites passed with **100% compliance**.

---

## 8. BUGS FOUND & FIXED DURING PILOT

1. **NumPy MaskError on Masked NetCDF Arrays**:
   - *Problem*: NetCDF4 returned `numpy.ma.MaskedArray` for arrays with `_FillValue`. Attempting to cast fill elements via `int(val)` or `float(val)` triggered `MaskError: Cannot convert masked element to a Python int.`
   - *Fix*: Handled masked arrays gracefully using `.filled(fill_value)` across MODIS, Sentinel-5P, and MERRA-2 readers before value extraction.
2. **Sentinel-5P Track Offset on 2023-07-20**:
   - *Problem*: Orbit 29877 on 2023-07-20 had an orbital swath whose westernmost boundary was at longitude $77.51^\circ\text{E}$, missing the easternmost border of Delhi ($77.35^\circ\text{E}$) by $\sim 17\text{ km}$.
   - *Fix*: Added boundary checking that flags non-intersecting orbit granules without crashing or creating fabricated zero-filled pixels.
3. **Summer Boundary Layer Peak in MERRA-2**:
   - *Problem*: The initial test threshold assumed $\text{PBLH} \le 4,500\text{ m}$. However, on 2023-04-21 during the pre-monsoon heatwave ($37.34^\circ\text{C}$, $9.07\%$ RH), intense thermal convection drove $\text{PBLH}$ to $4,660.91\text{ m}$.
   - *Fix*: Updated validation bounds to $5,000\text{ m}$ to align with documented Indo-Gangetic Plain convective boundary layer meteorology.

---

## 9. STORAGE & ARCHITECTURAL ROADMAP FOR FULL-YEAR 2023 ACQUISITION

In accordance with user instructions, the strategy for acquiring the remaining full-year 2023 data has been mathematically planned to guarantee **minimum storage consumption (<10 GB)**:

### 9.1 Storage Optimization Architecture
1. **Delhi-Only Spatial Slicing**:
   - **MERRA-2**: Server-side OPeNDAP spatial subsetting extracts only the $3 \times 3$ grid surrounding Delhi NCT ($23\text{ KB/day}$ instead of $800\text{ MB/day}$). Full year (365 days) will consume only **$\sim 8.4\text{ MB}$**.
   - **MODIS MAIAC**: Download daily sinusoidal tile `h24v06`, immediately crop the Delhi bounding box ($85 \times 80$ pixels), append to annual storage, and optionally prune raw tile downloads to maintain disk usage below **$4\text{ GB}$**.
   - **Sentinel-5P**: Query NASA CMR / CDSE for ONLY granules whose spatial polygon footprint intersects the Delhi NCT boundary polygon. Crop swath to Delhi bounding box immediately upon acquisition.
2. **Projected Storage Footprint**:
   - **Processed Delhi-Only Full-Year Data**: **$\sim 150 - 350\text{ MB}$**.
   - **Temporary Download Buffer**: **$\sim 4 - 6\text{ GB}$** (Well within Drive D's $117+\text{ GB}$ free space).

---

## 10. CONCLUSION & STOP

**Checkpoint 2 Pilot Preprocessing is 100% COMPLETE.**

- Preprocessing scripts are deterministic, reproducible, and tested.
- Zero synthetic data was used. Zero missing observations were fabricated.
- Raw files remain 100% cryptographically unchanged.
- Checkpoint 3, ML modeling, and feature merging have NOT been started.
- Awaiting user review and authorization before proceeding.
