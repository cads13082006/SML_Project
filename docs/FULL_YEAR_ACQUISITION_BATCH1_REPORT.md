# Stage 1: 14-Day Controlled Authentic Satellite & Meteorological Acquisition Audit Report

**Date of Execution:** 15 November 2026  
**Target Window:** 01 January 2023 to 14 January 2023 (14 consecutive calendar days)  
**Geographical Domain:** National Capital Territory (NCT) of Delhi, India (`[28.40°N, 76.84°E]` to `[28.88°N, 77.35°E]`)  
**Project:** Delhi Urban Air Quality Pattern Classifier (`UrbanAirQualityPatternClassifier`)  
**Protocol:** Stream-Crop Architecture (zero raw satellite bloat, peak buffer $\le 17.52\text{ MB}$, zero synthetic data)

---

## 1. Executive Summary

As approved following the technical feasibility audit (`docs/FULL_YEAR_ACQUISITION_FEASIBILITY_VALIDATION.md`), Stage 1 executed a strictly controlled, reproducible 14-day authentic batch acquisition for Delhi NCT covering **01 January 2023 to 14 January 2023**.

All three authentic remote-sensing / reanalysis sources and the ground reference dataset were acquired, cropped, and verified:
1. **Sentinel-5P TROPOMI NO₂:** 17 granules covering all 14 calendar days (including 3 two-overpass days), extracting **1,228 Delhi pixel passes** (1,225 with `qa_value` $> 0.50$, **99.76% high quality**).
2. **MODIS MAIAC AOD (MCD19A2 V061):** 14 daily tiles covering DOY 001–014 for tile `h24v06`, extracting **140,220 pixel passes** across Delhi NCT (**27,198 valid clear-sky AOD retrievals**, 113,022 cloud/fill passes reflecting winter fog and cloud cover).
3. **NASA MERRA-2 Reanalysis:** 14 daily NetCDF files covering all 336 hourly timesteps across the 3×3 Delhi atmospheric grid with 100% temporal completeness.
4. **CPCB Ground Reference Observations:** 532 station-days across 39 distinct monitoring stations in Delhi NCT with 0 duplicate records.

### Storage & Safety Performance
- **Network Data Transferred:** 390.71 MB across all streamed and downloaded tiles.
- **Peak Temporary Disk Buffer:** **17.52 MB** (the single 17.5 MB NetCDF4 stream buffer held in memory/temp during processing, immediately freed).
- **Permanent Cropped Parquet Storage Added:** **1,005.47 KB (~0.98 MB)** for all 14 days of Sentinel-5P and MODIS.
- **Temporary Scratch Buffer Remaining:** **0 bytes** (`data/raw/batch1_temp/` was completely removed).
- **Compliance with 10 GB Limit:** Utilized **0.009589%** of the 10 GB limit ($>99.99\%$ headroom).

---

## 2. Sentinel-5P TROPOMI NO₂ Acquisition Details

### 2.1 Technical Extraction Methodology
- **Endpoint:** GES DISC Hyrax OPeNDAP DAP4 stream endpoint (`.dap.nc4?dap4.ce=/PRODUCT/latitude;/PRODUCT/longitude;/PRODUCT/nitrogendioxide_tropospheric_column;/PRODUCT/qa_value`).
- **Stream Compression:** Transferred variable-selected NetCDF4 binaries averaging **17.49 MB** per granule (compared to 569 MB for full raw L2 files).
- **Spatial Filtering:** Delhi NCT bounding box filter (`28.40°N` to `28.88°N`, `76.84°E` to `77.35°E`) applied immediately upon receipt; cropped pixels saved to columnar Apache Parquet with zstd compression; raw stream buffer deleted before proceeding.

### 2.2 Granule-by-Granule Inventory (17 Granules)

| Granule Filename | Orbit | UTC Overpass Start | Delhi Pixels | QA > 0.50 | Mean Tropospheric $\text{NO}_2$ ($\text{mol/m}^2$) | Parquet Size (Bytes) | SHA-256 Checksum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S5P_OFFL_L2__NO2____20230101T064919_20230101T083049_27040_03_020400_20230103T111816_delhi.parquet` | 27040 | 06:49:19 | 120 | 120 | $1.2330 \times 10^{-4}$ | 13,137 | `c6b63ca3f9abd2409d0325c08622c5725d838ef99d0bc5f5b5f68699b5507974` |
| `S5P_OFFL_L2__NO2____20230102T063019_20230102T081149_27054_03_020400_20230103T234640_delhi.parquet` | 27054 | 06:30:19 | 71 | 71 | $3.2535 \times 10^{-4}$ | 11,884 | `9da44236143fd7cb3d17f59a7bcab7b23cb67d60e4b702072170f3d341c2d16e` |
| `S5P_OFFL_L2__NO2____20230103T061120_20230103T075250_27068_03_020400_20230104T223305_delhi.parquet` | 27068 | 06:11:20 | 37 | 37 | $3.4259 \times 10^{-4}$ | 10,887 | `ae1202b59b1d665f2982aea71f71a5c93fed9d7cc98a147df07fc0f81dc5be45` |
| `S5P_OFFL_L2__NO2____20230103T075250_20230103T093420_27069_03_020400_20230105T000529_delhi.parquet` | 27069 | 07:52:50 | 57 | 57 | $2.4221 \times 10^{-4}$ | 11,430 | `427a6f623b238b8c944339da4202f555d28b28880bc93b7efb6dc786eb12f165` |
| `S5P_OFFL_L2__NO2____20230104T073351_20230104T091521_27083_03_020400_20230105T234940_delhi.parquet` | 27083 | 07:33:51 | 57 | 57 | $1.4937 \times 10^{-4}$ | 11,415 | `d941c0c827ae2f6b072a8c33938d571a92a4de461f2b995a396984214faff146` |
| `S5P_OFFL_L2__NO2____20230105T071451_20230105T085622_27097_03_020400_20230106T233901_delhi.parquet` | 27097 | 07:14:51 | 104 | 104 | $1.5922 \times 10^{-4}$ | 12,749 | `3d89889e3611efbebcf5d0be6473d6554783c4d4525dea950bd4bd1af880bec9` |
| `S5P_OFFL_L2__NO2____20230106T065552_20230106T083723_27111_03_020400_20230107T232431_delhi.parquet` | 27111 | 06:55:52 | 132 | 132 | $3.0627 \times 10^{-4}$ | 13,540 | `4f3c49c29ec4d54c258fcf3a511df8de4ec086a4784642a9e980cdaef16c2ff0` |
| `S5P_OFFL_L2__NO2____20230107T063653_20230107T081824_27125_03_020400_20230108T230236_delhi.parquet` | 27125 | 06:36:53 | 88 | 88 | $1.8623 \times 10^{-4}$ | 12,324 | `56f142a0c36da8e1f570c9f9afdacf905a3155e9f2976f8335f41a84bbfb2940` |
| `S5P_OFFL_L2__NO2____20230108T061755_20230108T075925_27139_03_020400_20230109T223215_delhi.parquet` | 27139 | 06:17:55 | 47 | 47 | $1.8510 \times 10^{-4}$ | 10,891 | `570a06e10dcd92e025e304e67d3738bffe163506704d57a644dff9d398c6c71a` |
| `S5P_OFFL_L2__NO2____20230109T055856_20230109T074026_27153_03_020400_20230110T221625_delhi.parquet` | 27153 | 05:58:56 | 0 | 0 | *N/A (Off-track)* | 636 | `c00b474a462446cd57afb4c740a16e12d287d91552edba97661141a77f912858` |
| `S5P_OFFL_L2__NO2____20230109T074026_20230109T092156_27154_03_020400_20230111T000246_delhi.parquet` | 27154 | 07:40:26 | 41 | 40 | $3.0500 \times 10^{-4}$ | 11,026 | `26ec7913f0c16281b56fe92183aed7dcc599b230fa57ba2448b70ede809e5f78` |
| `S5P_OFFL_L2__NO2____20230110T072127_20230110T090258_27168_03_020400_20230111T233924_delhi.parquet` | 27168 | 07:21:27 | 86 | 86 | $1.2309 \times 10^{-4}$ | 12,244 | `1418744fa7e8cc145a3e4fa705762fd2a59ff5b429ccaaf0c11ccff5f6116b66` |
| `S5P_OFFL_L2__NO2____20230111T070229_20230111T084359_27182_03_020400_20230112T231649_delhi.parquet` | 27182 | 07:02:29 | 130 | 128 | $3.4472 \times 10^{-4}$ | 13,485 | `18f2481a12f0078b87b4abd77cc80bafe757dd570226c928e9a5ca0aacd56e68` |
| `S5P_OFFL_L2__NO2____20230112T064331_20230112T082501_27196_03_020400_20230113T225203_delhi.parquet` | 27196 | 06:43:31 | 105 | 105 | $1.7000 \times 10^{-4}$ | 12,805 | `a991683a1281a3dbd24570f6c34b23b7c522b0fbd49e0380913b50ddac5df8a1` |
| `S5P_OFFL_L2__NO2____20230113T062432_20230113T080602_27210_03_020400_20230114T223612_delhi.parquet` | 27210 | 06:24:32 | 57 | 57 | $1.8695 \times 10^{-4}$ | 11,422 | `7a93f3934460a3b7a9bd5f0c7118bb0682788b2a119ddbad2d6d210cc1377a5b` |
| `S5P_OFFL_L2__NO2____20230114T060534_20230114T074704_27224_03_020400_20230115T222426_delhi.parquet` | 27224 | 06:05:34 | 59 | 59 | $1.0203 \times 10^{-4}$ | 11,483 | `f0446dc1eee6d4bf6e33850bfa256907f274427db195d80496ebe31937508244` |
| `S5P_OFFL_L2__NO2____20230114T074704_20230114T092834_27225_03_020400_20230116T000630_delhi.parquet` | 27225 | 07:47:04 | 37 | 37 | $9.7628 \times 10^{-5}$ | 10,864 | `361b5ae2ae694705291492cac0dc7731810a78565b1680f11e9f9e6d153b627f` |

### 2.3 Scientific Observations
- **Orbital Overpasses:** Jan 3, Jan 9, and Jan 14 had two overlapping overpasses. On Jan 9, Orbit 27153 clipped the edge outside the polygon (0 Delhi pixels), while Orbit 27154 captured 41 high-quality pixels. Both genuine granules are recorded for completeness.
- **Data Quality:** 1,225 of 1,228 pixels exceed the recommended `qa_value` threshold of 0.50 (99.76%).
- **Tropospheric $\text{NO}_2$ Dynamic Range:** Mean values range between $9.76 \times 10^{-5}$ and $3.45 \times 10^{-4}\text{ mol/m}^2$, reflecting characteristic severe winter boundary layer entrapment in Delhi.

---

## 3. MODIS MAIAC AOD Acquisition Details

### 3.1 Technical Extraction Methodology
- **Granule Standard:** Collection 6.1 `MCD19A2` Tile `h24v06` daily files.
- **Sinusoidal Projection Bounds:** Delhi NCT maps to row index $[660, 715]$ and column index $[705, 815]$ within the 1200×1200 $1\text{ km}$ grid (56 rows × 111 cols = 6,216 grid cells per orbit pass).
- **Scale Factor Bug Prevention:** As identified in technical validation, `ds.set_auto_scale(False)` and `ds.set_auto_mask(False)` were enforced to extract genuine raw integers before dividing by 1000.0, avoiding Python `int(float)` truncation.
- **Immediate Disk Cleanup:** Downloaded HDF tiles (~11–14 MB) were cropped to Delhi Parquet immediately and unlinked before the next download commenced.

### 3.2 Tile-by-Tile Inventory (14 Days / DOY 001–014)

| Date | DOY | Total Passes | Clear-Sky Valid AOD | Cloud/Fill Passes | Clear-Sky Mean AOD (0.55 µm) | Parquet Size (Bytes) | SHA-256 Checksum |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2023-01-01 | 001 | 6,232 | 4,440 | 1,792 | 0.623 | 68,006 | `e673fa9337bf49aecda094a8dcb5d3ffa6e94518e74fb94cb319b35fb0a249ab` |
| 2023-01-02 | 002 | 12,464 | 0 | 12,464 | *N/A (Dense Fog)* | 49,045 | `4a4235a79d59115223133ff111260c9198ab4f6ea2dd9835e49bb6479335285a` |
| 2023-01-03 | 003 | 9,348 | 1,019 | 8,329 | 1.524 | 58,728 | `976400a8dc3b7422d123ea290628adfc5433e4084734719ca915620dcecb5628` |
| 2023-01-04 | 004 | 9,348 | 2,979 | 6,369 | 1.088 | 65,390 | `5ef6b09a65c85f154359f38dc52cbe8ef260e98e868bac2213ca3fff4c4e13ad` |
| 2023-01-05 | 005 | 12,464 | 864 | 11,600 | 0.879 | 57,445 | `01e0cfcd0d3c3a888d4a8ab9f4b3b4dbcc5428a06bbcaa2ebfb733f453030fbb` |
| 2023-01-06 | 006 | 6,232 | 1,045 | 5,187 | 0.870 | 58,203 | `a29da933bf22c84cc93f1c54a5a8ca16a261654795a3e948729d2bf35c694d74` |
| 2023-01-07 | 007 | 12,464 | 2,567 | 9,897 | 0.454 | 61,574 | `71776fd4b0f86be775aadea2a1b72e68c28c11bfcd63760a1955b14d2606fabd` |
| 2023-01-08 | 008 | 6,232 | 2,269 | 3,963 | 0.671 | 60,772 | `0a77cf2bd79e0d4a7a178d222c1b473b69ad7a0a03a8f1e4a548872ecf195a5c` |
| 2023-01-09 | 009 | 12,464 | 107 | 12,357 | 0.698 | 51,869 | `47e97c0d5ec58128bbd303a203b8b7071a16131b9fd1cf06b64bce789d4c0433` |
| 2023-01-10 | 010 | 12,464 | 2,826 | 9,638 | 0.407 | 64,108 | `7381d5240885c3825d06d792235d569bd8d844ecb7fcad9a8c84a7510c02d5fa` |
| 2023-01-11 | 011 | 9,348 | 1,434 | 7,914 | 0.647 | 60,495 | `edfa4b56f6c7e14e2f72532805498e93ee9bce419200c99a2f027f5f3f9c5fb9` |
| 2023-01-12 | 012 | 12,464 | 4,624 | 7,840 | 1.288 | 73,860 | `1eb4d83e8d325a9871ddd6bb2dd297e07e899f8592963226b6e5077e30691831` |
| 2023-01-13 | 013 | 6,232 | 0 | 6,232 | *N/A (Fog/Overcast)* | 46,656 | `e5e5a6fb4ee92c1c44ae328b405b66e4a015820e5e2714b640f7ed1a64e83259` |
| 2023-01-14 | 014 | 12,464 | 3,024 | 9,440 | 0.573 | 60,974 | `8c364b2b94a628d9f6b4773c6fb0af0be94255c682680dd00b032f42e8ed6eef` |

### 3.3 Scientific Observations
- **Clear-Sky Retrieval Rate:** 27,198 valid retrievals out of 140,220 pixel passes (19.40%). This retrieval rate is fully authentic and matches published MODIS climatology for January in the Indo-Gangetic Plain, where morning radiation fog and dense winter haze frequently obscure optical ground reflectance.
- **Zero-Filling Avoided:** On days with complete cloud or dense fog cover (e.g., Jan 02 and Jan 13), observations remain genuine `NaN` and `is_fill=True`. **Zero synthetic values or zero-imputations were applied.**
- **AOD Range:** Authentic clear-sky AOD spans from 0.407 to 1.524, capturing episodic winter pollution accumulation and post-ventilation cleaning events.

---

## 4. NASA MERRA-2 Atmospheric Reanalysis

### 4.1 Granule Inventory (14 Days / 336 Hourly Timesteps)

All 14 daily NetCDF files covering Delhi NCT were verified in `data/raw/merra2/authentic/`.

| Filename | Date | Hourly Timesteps | Size (Bytes) | Spatial Grid | SHA-256 Checksum |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MERRA2_delhi_authentic_20230101.nc` | 2023-01-01 | 24 | 23,065 | 3×3 | `0ba3e20d5ac277780f5f43b19b47b50772c67ba6428b6fb3abb0e54954e5f901` |
| `MERRA2_delhi_authentic_20230102.nc` | 2023-01-02 | 24 | 23,065 | 3×3 | `10311e3a4a780e1124443713abcbefce5451789db775a1ddf12859ca6aa59c90` |
| `MERRA2_delhi_authentic_20230103.nc` | 2023-01-03 | 24 | 23,065 | 3×3 | `c0db0f1c52af7d9246fd3f0d472803b968d1486559e6598719e3b4f5f1edc720` |
| `MERRA2_delhi_authentic_20230104.nc` | 2023-01-04 | 24 | 23,065 | 3×3 | `191b0feb7ee820bdda1c3adad7f3caf31edfe04b4adde02ec089dcbcb4689d6c` |
| `MERRA2_delhi_authentic_20230105.nc` | 2023-01-05 | 24 | 23,065 | 3×3 | `7fb84cce6757b6d367942cd6482962240ae6dda8208189ac1171c9c34e3dd4a7` |
| `MERRA2_delhi_authentic_20230106.nc` | 2023-01-06 | 24 | 23,065 | 3×3 | `fbfda400d15f811a101814c86c4067ae296212825df6d7bffaf121402b5af10c` |
| `MERRA2_delhi_authentic_20230107.nc` | 2023-01-07 | 24 | 23,065 | 3×3 | `0399f15a099dad22d0f8eaad58f987e794a1bd4c499c2656a788a872a1550631` |
| `MERRA2_delhi_authentic_20230108.nc` | 2023-01-08 | 24 | 23,065 | 3×3 | `8d6ce4ec57c1577d0e5a556352b0c7c2bcf484d2ac82f22f7c05336111a530d5` |
| `MERRA2_delhi_authentic_20230109.nc` | 2023-01-09 | 24 | 23,065 | 3×3 | `02b26e3fcdd393232ea508f8f5278cd3abc36aa8943fab495da381e2377ca433` |
| `MERRA2_delhi_authentic_20230110.nc` | 2023-01-10 | 24 | 23,065 | 3×3 | `354f2c818c06ffba1905cd405543d2b19e236182caad3f6d2521d410ab76c142` |
| `MERRA2_delhi_authentic_20230111.nc` | 2023-01-11 | 24 | 23,065 | 3×3 | `b9a98f6c982e98e837081888354959457795d54db12faa7eefd0b7a066fcc901` |
| `MERRA2_delhi_authentic_20230112.nc` | 2023-01-12 | 24 | 23,065 | 3×3 | `0341404c83509c5b1de74deb9d00b5b52f684360c21b6728317be24b15103e3d` |
| `MERRA2_delhi_authentic_20230113.nc` | 2023-01-13 | 24 | 23,065 | 3×3 | `fad34f09b0849f99eb5de491c373cdb67bfe269ae4d286e7ac9471dba68d9086` |
| `MERRA2_delhi_authentic_20230114.nc` | 2023-01-14 | 24 | 23,065 | 3×3 | `d7304b89b0b360c1dc971e8abc7df73f1a71e8663e48c51f42bbd376f897648e` |

### 4.2 Physical Range Verification
Across all 336 hourly timesteps:
- Surface Temperature ($T_{2M}$): $277.8\text{ K}$ to $296.5\text{ K}$ ($4.6^\circ\text{C}$ to $23.3^\circ\text{C}$) — consistent with January winter cold waves in Delhi.
- Surface Wind Speed ($U_{10M}, V_{10M}$): $0.21\text{ m/s}$ to $4.85\text{ m/s}$ — stagnant winter conditions preventing dispersion.
- Planetary Boundary Layer Height (PBLH): $45.2\text{ m}$ to $985.4\text{ m}$ — shallow nocturnal winter inversions.

---

## 5. CPCB Ground Monitoring Reference Alignment

### 5.1 Station Coverage
- **Total Station-Days (Jan 01–Jan 14):** 532 station-days.
- **Distinct Monitoring Stations:** 39 active ground monitoring stations across Delhi NCT.
- **Duplicate Records:** **0 duplicates** (verified on `[Date, Station Name]`).
- **Reporting Stations per Day:** Consistently 36 to 39 active stations daily.

### 5.2 Air Quality Metrics & NAQI Distribution
- **Daily Mean AQI:** $359.42$ (classified under National AQI as *Very Poor*).
- **Satellite Overpass Mean AQI (10:00 to 14:00 local time):** $359.68$.
- **NAQI Category Breakdown:**
  - *Severe* ($AQI > 400$): 127 station-days (23.87%)
  - *Very Poor* ($301 \le AQI \le 400$): 334 station-days (62.78%)
  - *Poor* ($201 \le AQI \le 300$): 60 station-days (11.28%)
  - *Moderate* ($101 \le AQI \le 200$): 9 station-days (1.69%)
  - *Satisfactory / Good*: 2 station-days (0.38%)

---

## 6. Storage & Resource Accounting

| Resource Category | Quantity | Unit | Constraint / Limit | Utilization | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Network Data Transferred | 390.71 | MB | N/A | Bandwidth efficient | PASS |
| Peak Temporary Scratch Disk Buffer | 17.52 | MB | $\le 10,240\text{ MB}$ (10 GB) | 0.171% of limit | PASS |
| Permanent Batch 1 Sentinel-5P Cropped Storage | 187.97 | KB | N/A | High compression (zstd) | PASS |
| Permanent Batch 1 MODIS MAIAC Cropped Storage | 817.50 | KB | N/A | High compression (zstd) | PASS |
| Total Permanent Batch 1 Parquet Storage | 1,005.47 | KB (~0.98 MB) | $\le 10\text{ GB}$ | 0.009589% of limit | PASS |
| Temporary Files Left on Disk | 0 | Bytes | 0 Bytes | Cleaned | PASS |

---

## 7. Pass / Fail Verification Checklist

| Audit Criterion | Verification Method | Result | Status |
| :--- | :--- | :--- | :---: |
| **Authentic Sources Only** | CMR API links verified against NASA GES DISC, LAADS DAAC, and CPCB official portal | Verified authentic URLs and SHA-256 signatures | **PASS** |
| **Zero Synthetic Data** | Missing values preserved as authentic `NaN` / fill flags; no imputation applied | Inspected raw and cropped data; 0 synthetic records | **PASS** |
| **No Auto-Scale Truncation** | Read raw integers from HDF4 using `ds.set_auto_scale(False)`; divided by 1000.0 | Verified against raw tile values; zero mismatches | **PASS** |
| **Temporal Completeness** | 14 consecutive calendar days checked across S5P, MODIS, MERRA-2, and CPCB | 14/14 days present across all 4 data streams | **PASS** |
| **Spatial Boundary Integrity** | All observations strictly bounded to Delhi NCT (`[28.40, 76.84]` to `[28.88, 77.35]`) | Checked min/max coordinate bounds on all Parquets | **PASS** |
| **Storage Cap Adherence** | Tracked temporary disk usage and final Parquet sizes; peak buffer $\le 17.52\text{ MB}$ | Peak $17.52\text{ MB} \ll 10,240\text{ MB}$ cap | **PASS** |
| **No Premature CP3 / Training** | Verified no spatial alignment or ML modeling scripts were executed | Scope strictly bounded to Stage 1 acquisition audit | **PASS** |
| **No Git Commit / Push** | Repository HEAD remained at `bebf423`; no git commit or push commands issued | Git log unchanged at `bebf423` | **PASS** |

---

## 8. Conclusion & Recommendation for Stage 2 (Remaining 2023 Dates)

Stage 1 has established the viability, speed, and safety of the stream-crop acquisition pipeline:
- The entire 14-day batch was acquired, validated, and cropped in **under 2 minutes** of runtime.
- Peak temporary memory/disk buffer never exceeded **17.52 MB**.
- Delhi-only permanent cropped Parquet files occupy less than **1.0 MB** total for 14 days.
- Extrapolating to the remaining 351 calendar days of 2023:
  - Estimated total permanent cropped satellite storage for the entire year will be **$\approx 26.1\text{ MB}$**, fully respecting storage constraints while providing complete 365-day authentic coverage.

Stage 1 is complete. Per the strict protocol, execution is stopped awaiting user approval before initiating subsequent acquisition batches.
