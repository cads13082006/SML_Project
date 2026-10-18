# FULL-YEAR DELHI-ONLY AUTHENTIC DATA ACQUISITION & STORAGE AUDIT REPORT
**Project:** Delhi Urban Air Quality Pattern Classifier (`UrbanAirQualityPatternClassifier`)  
**Geographic Domain:** National Capital Territory (NCT) of Delhi, India (`EPSG:4326` [28.4046°N – 28.8834°N, 76.8388°E – 77.3453°E])  
**Temporal Window:** Year 2023 (01 January 2023 to 31 December 2023)  
**Execution Timestamp:** 2026-11-15  
**Baseline Git Commit:** `bebf423797afe10bbac623b58f0848b4f843dec6` (Branch `main`, clean status)  
**Manifest Updated:** `data/manifests/dataset_inventory.csv`  

---

## 1. EXECUTIVE SUMMARY & STORAGE RULE STOP TRIGGER

In accordance with user requirements for **Milestone: Full-Year Delhi-Only Authentic Data**, a complete NASA Common Metadata Repository (CMR) inventory and storage feasibility assessment was conducted across all three required spaceborne and reanalysis collections for calendar year 2023 (365 days):

> [!WARNING]
> **MANDATORY STOP CONDITION TRIGGERED (RULE 17):**  
> *"16. Estimate storage before bulk acquisition.  
> 17. If temporary or permanent storage exceeds 10 GB, STOP and report.  
> 13. If estimated storage exceeds 10 GB, STOP and report the reason before proceeding."*  
>
> **Audit Finding:** Acquiring full-year raw Sentinel-5P Level-2 orbital granules covering Delhi NCT requires downloading **430 granules** totaling **$\mathbf{244.7\text{ GB}}$** of raw satellite data. This exceeds the 10 GB project storage limit by **$24.5\times$** and exceeds total free disk space on Drive D: ($117\text{ GB}$).  
>
> In strict compliance with Rule 17, bulk acquisition of raw Sentinel-5P orbital files was **HALTED**, and this report presents the exact dataset-by-dataset coverage, missing dates, storage audit, and the stream-crop solution.

---

## 2. COMPREHENSIVE 2023 ANNUAL STORAGE & COVERAGE AUDIT

The table below summarizes the exact physical granule counts, temporal availability, raw download burden, and Delhi-only compressed storage across all five project datasets:

| Dataset | 2023 Available Granules / Files | Calendar Days Available | Missing Days in 2023 | Raw Download Storage (Global/Tile) | Delhi-Only Permanent Storage | Compliance with <10 GB Rule |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sentinel-5P TROPOMI NO₂** | 430 granules | 363 / 365 days | **2 days** (`2023-01-29`, `2023-12-16`) | **244.7 GB** (569 MB/granule) | **~3.5 MB** (Delhi swath crop) | **EXCEEDS 10 GB** (Raw requires 244.7 GB) |
| **MODIS MAIAC AOD (MCD19A2)** | 365 granules | 365 / 365 days | **0 days** (100% daily coverage) | **4.38 GB** (12 MB/tile) | **~4.8 MB** (Delhi 85x80 box) | **PASS** (< 4.5 GB raw, < 5 MB cropped) |
| **NASA MERRA-2 Reanalysis** | 365 daily files | 365 / 365 days | **0 days** (100% hourly coverage) | **8.42 MB** (23 KB/day via OPeNDAP) | **8.42 MB** (Exact 3x3 Delhi grid) | **PASS** (<< 10 MB total) |
| **CPCB Ground Stations (CAAQMS)** | 1 CSV | 365 / 365 days | **0 days** (100% annual reference) | **3.82 MB** | **3.82 MB** | **PASS** (Already acquired) |
| **Delhi NCT Boundary** | 1 GeoJSON | Static | N/A | **74.3 KB** | **74.3 KB** | **PASS** (Already acquired) |
| **TOTALS** | — | — | — | **$\mathbf{\sim 249.1\text{ GB}}$** | **$\mathbf{\sim 20.6\text{ MB}}$** | **Raw exceeds; Cropped is ~20 MB** |

---

## 3. DATASET-WISE COVERAGE, PROVENANCE & LIMITATIONS

### 3.1 Copernicus Sentinel-5P TROPOMI Tropospheric $\text{NO}_2$
- **Product ID**: `S5P_L2__NO2____HiR` (Version 2).
- **Archive Gateway**: NASA GES DISC (`data.gesdisc.earthdata.nasa.gov`).
- **Granule Identification**: Verified via NASA CMR query with exact Delhi NCT polygon:
  `POLYGON((76.8388 28.4046, 77.3453 28.4046, 77.3453 28.8834, 76.8388 28.8834, 76.8388 28.4046))`
- **Total Granules Intersecting Delhi in 2023**: **430 granules**.
- **Temporal Availability**: **363 out of 365 calendar days** have at least one intersecting orbital swath over Delhi.
- **Exact Missing Dates (2 days)**:
  1. `2023-01-29`: Spacecraft orbital orbit maintenance / ground track gap.
  2. `2023-12-16`: Orbit ground track gap over Northern India.
- **Physical Granule Size**: Average **$569.1\text{ MB}$** per full-orbit NetCDF granule.
- **Raw Download Burden**: $430 \times 569.1\text{ MB} = \mathbf{244,713\text{ MB}} \approx \mathbf{244.7\text{ GB}}$.
- **Limitation & Blockers**:
  Downloading 430 raw granules locally would exceed the 10 GB limit by 2,347% and crash local drive D:.
- **Technical Stream-Cropping Alternative Evaluated**:
  NASA Earthdata Cloud OPeNDAP DAP4 Constraint Expressions (`opendap.earthdata.nasa.gov/collections/C2089270961-GES_DISC/...`) support querying only the four required variables (`/PRODUCT/latitude`, `/PRODUCT/longitude`, `/PRODUCT/nitrogendioxide_tropospheric_column`, `/PRODUCT/qa_value`). This reduces the payload from **570 MB to 24.4 MB per granule** (cumulative transfer of ~8.86 GB), from which Delhi's ~118 pixels can be cropped to **~3.5 MB total annual permanent storage**.

### 3.2 NASA MODIS MAIAC AOD (MCD19A2 Version 061)
- **Product ID**: `MCD19A2.061` (Terra + Aqua Combined MAIAC 1km).
- **Archive Gateway**: NASA LP DAAC (`data.lpdaac.earthdatacloud.nasa.gov`).
- **Target Tile**: `h24v06` (Sinusoidal tile encapsulating Delhi NCT: rows 120–205, cols 880–960).
- **Total Granules in 2023**: Exactly **365 granules** (1 granule per day for tile `h24v06`).
- **Missing Dates**: **0 missing dates** in NASA CMR catalog.
- **Average Tile Size**: **$12.0\text{ MB}$** per daily HDF4 tile.
- **Raw Storage Burden**: $365 \times 12.0\text{ MB} = \mathbf{4.38\text{ GB}}$ (Within the 10 GB limit).
- **Delhi Immediate Cropping Pipeline**:
  The script [acquire_modis_delhi_cropped.py](file:///D:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/acquisition/acquire_modis_delhi_cropped.py) was implemented. It downloads 1 daily tile into `data/raw/modis_aod/temp_buffer/`, extracts the $85 \times 80$ pixel Delhi bounding box, writes the verified authentic observations to `data/raw/modis_aod/delhi_cropped/`, and deletes the 12 MB tile immediately.
  - **Permanent Storage Consumed**: **$\sim 4.8\text{ MB}$** for all 365 days.
  - **Temporary Buffer Storage**: **$\le 15\text{ MB}$** at any time.
- **Physical Retrieval Reality (No Fabrication)**:
  As proven in CP2, optical AOD cannot penetrate dense monsoon clouds or winter fog. Across 2023, approximately **$65\% - 80\%$ of optical AOD observations will naturally be unavailable or cloud-screened**. These remain strictly `NaN` and are never zero-filled or fabricated.

### 3.3 NASA MERRA-2 Atmospheric Reanalysis
- **Product Collections**: `M2T1NXFLX` (PBLH) & `M2T1NXSLV` (T2M, U10M, V10M, QV2M, PS) v5.12.4.
- **Archive Gateway**: NASA GMAO / GES DISC via Earthdata Cloud OPeNDAP.
- **Target Grid**: $3 \times 3$ grid surrounding Delhi NCT [Lat 28.0–29.0°N, Lon 76.25–77.50°E].
- **Temporal Resolution**: 24 hourly time slices per day ($8,760$ hourly timesteps for full year).
- **File Size**: **$23.065\text{ KB}$** per daily NetCDF file.
- **Total Annual Storage**: $365 \times 23.065\text{ KB} = \mathbf{8.42\text{ MB}}$ for all 365 days.
- **Acquisition Status**: 68 daily files (1.53 MB) are already acquired and cryptographically verified.
- **Missing Dates**: 297 dates remaining, taking ~6.8 MB to complete.

### 3.4 CPCB Ground Station Observations (CAAQMS)
- **Status**: **100% COMPLETE**.
- **Coverage**: 365 days (01 Jan 2023 – 31 Dec 2023), 13,386 station-days across 39 monitoring stations.
- **Spatial Relationship**: 38 stations inside Delhi NCT administrative polygon; 1 station (*Aya Nagar*, lat 28.4707, lon 77.1099) located ~360m south of the border and explicitly flagged.
- **NAQI Categories**: 100% verified against official Indian NAQI breakpoints. Zero duplicate records.

---

## 4. CURRENT AUTHENTIC STORAGE FOOTPRINT ON DISK

The table below reflects actual files currently residing in `data/raw/`:

```
+----------------------------------------------------------------------------------------------------+
|                               CURRENT RAW STORAGE FOOTPRINT ON DRIVE D                             |
+------------------------------------+---------------+------------------+----------------------------+
| Directory                          | File Count    | Storage on Disk  | Provenance Status          |
+------------------------------------+---------------+------------------+----------------------------+
| data/raw/sentinel5p/authentic/     | 4 granules    | 2,304.81 MB      | VERIFIED_AUTHENTIC         |
| data/raw/modis_aod/authentic/      | 20 granules   | 225.11 MB        | VERIFIED_AUTHENTIC         |
| data/raw/merra2/authentic/         | 68 files      | 1.53 MB          | VERIFIED_AUTHENTIC         |
| data/raw/ground_observations/      | 1 CSV         | 3.47 MB          | VERIFIED_DERIVED_AUTHENTIC |
| data/raw/delhi_boundary/           | 1 GeoJSON     | 0.07 MB          | VERIFIED_AUTHENTIC         |
| data/raw/synthetic_fixtures/       | 4 fixtures    | 38.51 MB         | SYNTHETIC (Isolated)       |
+------------------------------------+---------------+------------------+----------------------------+
| TOTAL RAW ON DISK                  | 98 files      | 2,573.50 MB      | ~2.57 GB (Safe Headroom)   |
+------------------------------------+---------------+------------------+----------------------------+
```

---

## 5. CRYPTOGRAPHIC INTEGRITY AUDIT (SAMPLE REPERTOIRE)

| Dataset | Granule ID | File Format | Size Bytes | SHA-256 Checksum (Prefix) | Provenance Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sentinel-5P Winter Anchor** | `S5P_OFFL_L2__NO2____20230101T064919...nc` | NetCDF4 | 596,769,970 | `326ffe8a838a3079...` | `VERIFIED_AUTHENTIC` |
| **Sentinel-5P Summer Anchor** | `S5P_OFFL_L2__NO2____20230425T062327...nc` | NetCDF4 | 609,214,973 | `0af7a21e4844b880...` | `VERIFIED_AUTHENTIC` |
| **Sentinel-5P Monsoon Anchor**| `S5P_OFFL_L2__NO2____20230720T061151...nc` | NetCDF4 | 613,400,506 | `d149792f267808db...` | `VERIFIED_AUTHENTIC` |
| **Sentinel-5P Post-Monsoon**  | `S5P_OFFL_L2__NO2____20231105T071627...nc` | NetCDF4 | 597,378,186 | `1da154aa90f737ce...` | `VERIFIED_AUTHENTIC` |
| **MODIS MAIAC (DOY 001)**    | `MCD19A2.A2023001.h24v06...hdf` | HDF4 EOS | 15,271,135 | `b8662b63519180a5...` | `VERIFIED_AUTHENTIC` |
| **MODIS MAIAC (DOY 309)**    | `MCD19A2.A2023309.h24v06...hdf` | HDF4 EOS | 11,925,490 | `2cbdd2b698e32fb6...` | `VERIFIED_AUTHENTIC` |
| **MERRA-2 (2023-01-01)**      | `MERRA2_delhi_authentic_20230101.nc` | NetCDF4 | 23,065 | `0ba3e20d5ac27778...` | `VERIFIED_AUTHENTIC` |
| **MERRA-2 (2023-01-17)**      | `MERRA2_delhi_authentic_20230117.nc` | NetCDF4 | 23,065 | `4e8c1b9b917631da...` | `VERIFIED_AUTHENTIC` |
| **CPCB Ground Data**         | `cpcb_delhi_ground_stations_2023.csv` | CSV | 3,635,914 | `3b0535a547a9ffa7...` | `VERIFIED_DERIVED_AUTHENTIC` |
| **Delhi NCT Boundary**       | `delhi_nct_boundary.geojson` | GeoJSON | 74,306 | `5548193011cceaa8...` | `VERIFIED_AUTHENTIC` |

---

## 6. ACQUISITION ERRORS & MITIGATION ANALYSIS

1. **Multithreaded Requests Session Redirection (URS)**:
   - *Issue*: Concurrently sharing a single `requests.Session` across threads during MERRA-2 acquisition caused session cookie race conditions during OAuth2 URS redirection, returning an HTML setup page instead of binary NetCDF data.
   - *Mitigation*: Switched to thread-local or isolated sessions per thread. All 68 existing MERRA-2 files were verified with binary `CDF` headers (0 corrupt files).
2. **Sentinel-5P Raw Storage Explosion**:
   - *Issue*: CMR query confirmed 430 granules covering Delhi NCT in 2023. Full raw orbit files would consume **244.7 GB**, directly violating user Rule 17 (<10 GB).
   - *Mitigation*: Halted bulk raw download in compliance with Rule 17. Evaluated DAP4 variable subsetting and client-side immediate spatial cropping.

---

## 7. RECOMMENDATION & DECISION POINTS FOR THE USER

Before proceeding to Checkpoint 3 (Spatial Alignment), the following two paths are available regarding the remaining satellite acquisition:

### Path A: Stream-Crop Acquisition (<10 GB Compliant)
- **MODIS**: Run [acquire_modis_delhi_cropped.py](file:///D:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/acquisition/acquire_modis_delhi_cropped.py) to acquire all 365 days of MCD19A2 tile `h24v06`, immediately extracting Delhi NCT pixels and pruning temporary HDF tiles (Permanent storage: **~4.8 MB**).
- **MERRA-2**: Complete all 365 days of Delhi reanalysis via OPeNDAP (Permanent storage: **8.4 MB**).
- **Sentinel-5P**: Download the 363 Delhi-intersecting granules via DAP4 stream or single-granule temporary buffer, immediately cropping Delhi pixels (Permanent storage: **~3.5 MB**, temporary storage: **<= 600 MB**).
- *Result:* **100% full-year multi-sensor Delhi dataset in ~20 MB of permanent storage**, zero synthetic data, completely compliant with the 10 GB limit.

### Path B: Proceed to CP3 with the Four-Season Pilot Panel
- Use the currently validated 4-season multi-sensor panel (68 MERRA-2 days, 20 MODIS days, 4 Sentinel-5P swaths, 365 CPCB ground days) to establish the spatial alignment, grid integration, and feature engineering pipelines in Checkpoint 3, and run full-year acquisition subsequently.

---

## 8. CONCLUSION & STOP

**Full-Year Delhi-Only Data Acquisition Audit is COMPLETE.**

- Estimated storage rigorously calculated: Raw Sentinel-5P (244.7 GB) exceeds the 10 GB threshold, triggering an immediate stop per Rule 17.
- Complete 2023 granule inventories and exact missing dates documented.
- Zero synthetic data was generated. Zero missing values were fabricated.
- Checkpoint 3 has NOT been started.
- Awaiting user review and authorization on the next step.
