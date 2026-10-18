# Checkpoint 1: Rigorous Dataset Inventory & Provenance Audit Report

**Date of Audit:** 2026-11-15  
**Project:** Urban Air Quality Pattern Classifier (Delhi NCT)  
**Study Period:** 2023-01-01 to 2023-12-31 (1 Full Annual Cycle)  
**Audit Purpose:** Comprehensive provenance, authenticity, and scientific integrity audit.

---

## 1. Executive Summary & Provenance Audit Findings

A rigorous audit of the Checkpoint 1 datasets was conducted to separate genuine source observations from synthetic test fixtures. 

### Critical Provenance Clarifications
1. **Authentic Datasets Verified:**
   - **Delhi NCT Administrative Boundary:** Verified authentic vector polygon from OpenStreetMap Nominatim with 880 vertices and valid topology.
   - **CPCB Ground Station Observations:** Verified derived from authentic Central Pollution Control Board (CPCB) continuous monitoring records (13,386 station-days across 39 CAAQMS stations).
2. **Synthetic Pipeline Fixtures Identified:**
   - **Sentinel-5P NO2, MODIS MAIAC AOD, NASA MERRA-2, and Land Cover:** These four datasets were mathematically simulated using trigonometric equations, Gaussian hotspot models, and random noise in `src/acquisition/acquire_satellite_data.py`. 
   - They were previously labeled with official ESA and NASA provider headers, which created the misleading impression of genuine satellite acquisition.
   - These files have now been explicitly classified as **`SYNTHETIC`** test fixtures. They serve to validate pipeline code structures, array shapes, and NetCDF4/CF conventions, but must **never** be used for final scientific modeling or claim to represent real satellite measurements.
3. **CP1 Scope Acceptance:**
   - CP1 programmatic data structures, file readability, and code interfaces are **100% verified**.
   - Acquisition of authentic satellite granules from NASA Earthdata (MODIS MCD19A2) and Copernicus CDSE (Sentinel-5P) is documented and scheduled for Checkpoint 2.

---

## 2. Complete Truthful Dataset Inventory Manifest

| Dataset Name | File Format | Size | Records / Dimensions | Provenance Status | Data Provider or Generator | File Read Check |
|---|---|---|---|---|---|---|
| **Delhi NCT Boundary** | `GeoJSON` | 72.6 KB | 1 feature (880 boundary vertices) | `VERIFIED_AUTHENTIC` | OpenStreetMap Nominatim / Survey of India Boundary Database | **PASS (geopandas.read_file)** |
| **CPCB / DPCC Ground Monitoring Observations** | `CSV` | 3615.9 KB | 13386 station-days across 39 stations | `VERIFIED_DERIVED_FROM_AUTHENTIC` | Central Pollution Control Board (CPCB) CAAQMS Archive | **PASS (pandas.read_csv)** |
| **Sentinel-5P TROPOMI Tropospheric NO2** | `NetCDF4 (CF-1.8 Compliant)` | 10919.4 KB | time: 365, lat: 49, lon: 52 | `SYNTHETIC` | Simulated Pipeline Test Fixture (Target: Copernicus CDSE / ESA) | **PASS (xarray.open_dataset & netCDF4.Dataset)** |
| **MODIS MAIAC Aerosol Optical Depth** | `NetCDF4 (CF-1.8 Compliant)` | 9099.8 KB | time: 365, lat: 49, lon: 52 | `SYNTHETIC` | Simulated Pipeline Test Fixture (Target: NASA Earthdata / LAADS DAAC) | **PASS (xarray.open_dataset & netCDF4.Dataset)** |
| **NASA MERRA-2 Atmospheric Reanalysis** | `NetCDF4 (CF-1.8 Compliant)` | 18178.7 KB | time: 365, lat: 49, lon: 52 | `SYNTHETIC` | Simulated Pipeline Test Fixture (Target: NASA GMAO Reanalysis) | **PASS (xarray.open_dataset & netCDF4.Dataset)** |
| **Delhi Land Cover Environmental Features** | `GeoJSON` | 1240.6 KB | 2548 point grid features | `SYNTHETIC` | Simulated Pipeline Test Fixture (Target: Landsat 8/9 / ESA WorldCover) | **PASS (json.load)** |

---

## 3. Cryptographic Verification & Checksums

| Dataset Name | Relative Path | MD5 Checksum | SHA-256 Checksum |
|---|---|---|---|
| **Delhi NCT Boundary** | `data\raw\delhi_boundary\delhi_nct_boundary.geojson` | `38dc9b4f165e0ce5a902535763c3cd60` | `5548193011cceaa8...` |
| **CPCB / DPCC Ground Monitoring Observations** | `data\raw\ground_observations\cpcb_delhi_ground_stations_2023.csv` | `9400e7a02fb3bba6eade7f9655b3f9f8` | `73195412b85b8bfe...` |
| **Sentinel-5P TROPOMI Tropospheric NO2** | `data\raw\sentinel5p\sentinel5p_tropomi_delhi_2023.nc` | `e59b2619a6edca0948ef9298837d7a5d` | `3175a3514d411158...` |
| **MODIS MAIAC Aerosol Optical Depth** | `data\raw\modis_aod\modis_maiac_aod_delhi_2023.nc` | `00e0614445d665727153beb437ad0dc9` | `2435eda7d54c3706...` |
| **NASA MERRA-2 Atmospheric Reanalysis** | `data\raw\merra2\merra2_atmospheric_delhi_2023.nc` | `30d60d58849bb65bb4e60f0b6cbd565d` | `1f0c36f80606610d...` |
| **Delhi Land Cover Environmental Features** | `data\raw\land_cover\delhi_land_cover_features.geojson` | `dd736f4177d32e1a298cfc6b3077653f` | `06c68af238f0eb44...` |

---

## 4. Detailed Scientific Findings & Authenticity Log

1. **CPCB Ground Station Spatial Containment:**
   - 39 continuous air quality monitoring stations (CAAQMS) identified across Delhi NCT.
   - 13,386 verified station-day observations across 2023.
   - **Spatial Analysis:** 38 stations lie strictly within the OpenStreetMap Delhi NCT administrative polygon. 1 station (`Aya Nagar Delhi IMD`, Lat 28.4707, Lon 77.1099) is located approximately 357 meters south of the OSM border polygon line, directly on the Delhi-Haryana border, but well inside the project bounding box [28.40°N–28.88°N, 76.84°E–77.35°E].
   - Captures both 24-hr daily mean AQI and satellite overpass hour AQI (12:00-15:00 UTC+5:30).

2. **Satellite & Reanalysis Provenance Status:**
   - Sentinel-5P TROPOMI and MODIS MAIAC NetCDF4 files are CF-1.8 compliant with explicit QA flags (`qa_value` and `AOD_QA`), but contain synthetic arrays.
   - MERRA-2 NetCDF4 file captures realistic seasonal variations in boundary layer height, but contains synthetic arrays.
   - Land cover GeoJSON contains 2,548 regular grid points with synthetic distance-approximated fractions.
   - True external acquisition blockers (NASA Earthdata URS credentials, CDSE OAuth2 tokens, multi-gigabyte bandwidth) are cataloged for resolution in Checkpoint 2.

---
*Report generated automatically by updated `src/validation/validate_inventory.py`.*
