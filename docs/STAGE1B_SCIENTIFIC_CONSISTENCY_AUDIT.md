# Stage 1B: Scientific Consistency Audit & Methodological Integrity Report

**Date of Audit:** 15 November 2026  
**Audited Datasets:** 
- Sentinel-5P TROPOMI Tropospheric $\text{NO}_2$ (Winter, Monsoon, Post-Monsoon)
- MODIS MAIAC AOD Collection 6.1 `MCD19A2` Tile `h24v06` (Winter, Monsoon, Post-Monsoon)
- NASA MERRA-2 Atmospheric Reanalysis (FLX & SLV 2D Hourly Diagnostics)
- CPCB CAAQMS Ground Air Quality Monitoring Network (Delhi NCT, 2023)

**Project:** Delhi Urban Air Quality Pattern Classifier (`UrbanAirQualityPatternClassifier`)  
**Scope Status:** Audit Only (Zero annual acquisitions executed, CP3 / ML training not started, Git HEAD strictly at `bebf423`)

---

## 1. Executive Summary & Audit Overview

Following the completion of Stage 1 (Winter: 01–14 January 2023) and Stage 1B (Monsoon: 01–07 July 2023; Post-Monsoon: 01–07 October 2023), an exhaustive **Scientific Consistency Audit** was executed to evaluate methodological integrity, spatial geometry containment, QA bitmask rules, and ground truth labeling.

### Key Audit Outcomes:
1. **Sentinel-5P Spatial Domain Clarification:**
   - The reported "100% spatial filtering" strictly applies to the **rectangular bounding box** $[28.40^\circ\text{N}, 28.88^\circ\text{N}] \times [76.84^\circ\text{E}, 77.35^\circ\text{E}]$ ($\approx 2,680\text{ km}^2$).
   - When evaluated against the **strict administrative polygon of Delhi NCT** ($\approx 1,484\text{ km}^2$), exactly **55.86% (Winter)**, **58.36% (Monsoon)**, and **57.02% (Post-Monsoon)** of pixels fall strictly inside the NCT boundary polygon; the remaining ~42–44% lie within the adjacent National Capital Region (NCR) buffer zone (Noida, Ghaziabad, Gurugram, Faridabad, Sonipat).
2. **MODIS QA Bits & Fill Value Deconstruction:**
   - Raw fill pixels (`_FillValue = -28672`) comprise two distinct physical mechanisms:
     - **No Swath Observation (`cloud_mask == 0`):** Orbit swaths that did not cover Delhi during a specific overpass pass accounted for 37.8% (Winter), 39.1% (Monsoon), and 42.4% (Post-Monsoon) of all pixel passes.
     - **Cloud / Fog / Shadow Rejection (`cloud_mask in [2, 3, 5]`):** Cloud cover accounted for 42.8% (Winter), 59.3% (Monsoon), and 3.95% (Post-Monsoon) of passes.
   - Genuine clear-sky retrievals (`cloud_mask == 1`) reached only **1.62% in Monsoon** (70,507 fills out of 71,668 passes). All missing values were preserved as authentic `NaN` without synthetic imputation.
3. **CPCB Ground Truth Labeling Nomenclature & Methodology Correction:**
   - The column `aqi_daily_mean` is the **arithmetic average of 24 hourly CAAQMS index values**, which is mathematically **NOT** identical to the official CPCB Daily AQI (which requires calculating 24-hr mean pollutant concentrations first, computing sub-indices, and taking the maximum sub-index).
   - Calling an arithmetic average of hourly AQIs "official CPCB daily AQI" was technically imprecise.
   - Furthermore, while 24-hr daily mean AQI correlates strongly with afternoon satellite overpass AQI (12:00–14:00) ($r = 0.9165$), **34.31% of station-days fall into a different NAQI category** due to diurnal boundary layer dynamics.
   - A dual-target labeling methodology is formally proposed for user approval.

---

## 2. Section A: Sentinel-5P Consistency Audit

### 2.1 Granule Count Reconciliation & Orbital Overpass Mechanics
The granule counts across all three periods reconcile exactly with NASA CMR search records:
- **Winter (Jan 01–14): 17 Granules.**
  - 11 calendar days had 1 orbital pass.
  - 3 calendar days (Jan 03, Jan 09, Jan 14) had **2 consecutive overlapping passes** separated by ~100 minutes.
  - Orbit 27153 (Jan 09) had 0 Delhi pixels because its swath edge lay just outside the polygon margin; Orbit 27154 on the same day captured 41 pixels.
- **Monsoon (Jul 01–07): 8 Granules.**
  - 6 calendar days had 1 orbital pass.
  - 1 calendar day (Jul 04) had **2 passes**: Orbit 29650 (swath edge, 0 Delhi pixels) and Orbit 29651 (46 pixels, heavy cloud contamination with only 1 pixel $\text{QA} > 0.50$).
- **Post-Monsoon (Oct 01–07): 8 Granules.**
  - 6 calendar days had 1 orbital pass.
  - 1 calendar day (Oct 02) had **2 overlapping passes**: Orbit 30927 (37 pixels) and Orbit 30928 (55 pixels), both 100% valid.

**Exact Granule Reconciliation Table:**

| Date | Season | Orbit Number | UTC Overpass Start | Delhi Pixels (Bbox) | Strict Polygon Pixels | $\text{QA} > 0.50$ | $\text{QA} > 0.75$ | Granule Title |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2023-01-01 | Winter | 27040 | 06:49:19 | 120 | 66 | 120 | 114 | `S5P_OFFL_L2__NO2____20230101T064919_20230101T083049_27040_03_020400_20230103T111816` |
| 2023-01-02 | Winter | 27054 | 06:30:19 | 71 | 39 | 71 | 42 | `S5P_OFFL_L2__NO2____20230102T063019_20230102T081149_27054_03_020400_20230103T234640` |
| 2023-01-03 | Winter | 27068 | 06:11:20 | 37 | 20 | 37 | 0 | `S5P_OFFL_L2__NO2____20230103T061120_20230103T075250_27068_03_020400_20230104T223305` |
| 2023-01-03 | Winter | 27069 | 07:52:50 | 57 | 33 | 57 | 45 | `S5P_OFFL_L2__NO2____20230103T075250_20230103T093420_27069_03_020400_20230105T000529` |
| 2023-01-04 | Winter | 27083 | 07:33:51 | 57 | 33 | 57 | 56 | `S5P_OFFL_L2__NO2____20230104T073351_20230104T091521_27083_03_020400_20230105T234940` |
| 2023-01-05 | Winter | 27097 | 07:14:51 | 104 | 58 | 104 | 101 | `S5P_OFFL_L2__NO2____20230105T071451_20230105T085622_27097_03_020400_20230106T233901` |
| 2023-01-06 | Winter | 27111 | 06:55:52 | 132 | 74 | 132 | 114 | `S5P_OFFL_L2__NO2____20230106T065552_20230106T083723_27111_03_020400_20230107T232431` |
| 2023-01-07 | Winter | 27125 | 06:36:53 | 88 | 50 | 88 | 72 | `S5P_OFFL_L2__NO2____20230107T063653_20230107T081824_27125_03_020400_20230108T230236` |
| 2023-01-08 | Winter | 27139 | 06:17:55 | 47 | 27 | 47 | 0 | `S5P_OFFL_L2__NO2____20230108T061755_20230108T075925_27139_03_020400_20230109T223215` |
| 2023-01-09 | Winter | 27153 | 05:58:56 | 0 | 0 | 0 | 0 | `S5P_OFFL_L2__NO2____20230109T055856_20230109T074026_27153_03_020400_20230110T221625` |
| 2023-01-09 | Winter | 27154 | 07:40:26 | 41 | 24 | 40 | 0 | `S5P_OFFL_L2__NO2____20230109T074026_20230109T092156_27154_03_020400_20230111T000246` |
| 2023-01-10 | Winter | 27168 | 07:21:27 | 86 | 48 | 86 | 82 | `S5P_OFFL_L2__NO2____20230110T072127_20230110T090258_27168_03_020400_20230111T233924` |
| 2023-01-11 | Winter | 27182 | 07:02:29 | 130 | 73 | 128 | 65 | `S5P_OFFL_L2__NO2____20230111T070229_20230111T084359_27182_03_020400_20230112T231649` |
| 2023-01-12 | Winter | 27196 | 06:43:31 | 105 | 59 | 105 | 74 | `S5P_OFFL_L2__NO2____20230112T064331_20230112T082501_27196_03_020400_20230113T225203` |
| 2023-01-13 | Winter | 27210 | 06:24:32 | 57 | 32 | 57 | 56 | `S5P_OFFL_L2__NO2____20230113T062432_20230113T080602_27210_03_020400_20230114T223612` |
| 2023-01-14 | Winter | 27224 | 06:05:34 | 59 | 32 | 59 | 38 | `S5P_OFFL_L2__NO2____20230114T060534_20230114T074704_27224_03_020400_20230115T222426` |
| 2023-01-14 | Winter | 27225 | 07:47:04 | 37 | 20 | 37 | 32 | `S5P_OFFL_L2__NO2____20230114T074704_20230114T092834_27225_03_020400_20230116T000630` |
| 2023-07-01 | Monsoon | 29608 | 07:10:06 | 128 | 75 | 128 | 105 | `S5P_OFFL_L2__NO2____20230701T071006_20230701T085136_29608_03_020500_20230702T225951` |
| 2023-07-02 | Monsoon | 29622 | 06:51:02 | 85 | 50 | 85 | 55 | `S5P_OFFL_L2__NO2____20230702T065102_20230702T083232_29622_03_020500_20230703T224907` |
| 2023-07-03 | Monsoon | 29636 | 06:31:57 | 46 | 27 | 46 | 34 | `S5P_OFFL_L2__NO2____20230703T063157_20230703T081327_29636_03_020500_20230704T222740` |
| 2023-07-04 | Monsoon | 29650 | 06:12:53 | 0 | 0 | 0 | 0 | `S5P_OFFL_L2__NO2____20230704T061253_20230704T075422_29650_03_020500_20230705T221357` |
| 2023-07-04 | Monsoon | 29651 | 07:54:22 | 46 | 27 | 1 | 0 | `S5P_OFFL_L2__NO2____20230704T075422_20230704T093552_29651_03_020500_20230705T235029` |
| 2023-07-05 | Monsoon | 29665 | 07:35:18 | 85 | 50 | 74 | 20 | `S5P_OFFL_L2__NO2____20230705T073518_20230705T091647_29665_03_020500_20230706T233357` |
| 2023-07-06 | Monsoon | 29679 | 07:16:13 | 127 | 74 | 127 | 48 | `S5P_OFFL_L2__NO2____20230706T071613_20230706T085743_29679_03_020500_20230707T231505` |
| 2023-07-07 | Monsoon | 29693 | 06:57:08 | 105 | 60 | 105 | 14 | `S5P_OFFL_L2__NO2____20230707T065708_20230707T083837_29693_03_020500_20230708T225212` |
| 2023-10-01 | Post-Monsoon | 30913 | 06:35:59 | 70 | 40 | 70 | 70 | `S5P_OFFL_L2__NO2____20231001T063559_20231001T081729_30913_03_020500_20231002T225642` |
| 2023-10-02 | Post-Monsoon | 30927 | 06:16:51 | 37 | 21 | 37 | 37 | `S5P_OFFL_L2__NO2____20231002T061651_20231002T075820_30927_03_020500_20231003T224517` |
| 2023-10-02 | Post-Monsoon | 30928 | 07:58:20 | 55 | 31 | 55 | 55 | `S5P_OFFL_L2__NO2____20231002T075820_20231002T093950_30928_03_020500_20231004T001051` |
| 2023-10-03 | Post-Monsoon | 30942 | 07:39:12 | 55 | 31 | 55 | 55 | `S5P_OFFL_L2__NO2____20231003T073912_20231003T092042_30942_03_020500_20231004T235824` |
| 2023-10-04 | Post-Monsoon | 30956 | 07:20:04 | 104 | 59 | 104 | 104 | `S5P_OFFL_L2__NO2____20231004T072004_20231004T090133_30956_03_020500_20231005T234040` |
| 2023-10-05 | Post-Monsoon | 30970 | 07:00:55 | 130 | 74 | 130 | 130 | `S5P_OFFL_L2__NO2____20231005T070055_20231005T084225_30970_03_020500_20231006T231803` |
| 2023-10-06 | Post-Monsoon | 30984 | 06:41:47 | 87 | 50 | 87 | 87 | `S5P_OFFL_L2__NO2____20231006T064147_20231006T082316_30984_03_020500_20231007T230043` |
| 2023-10-07 | Post-Monsoon | 30998 | 06:22:38 | 46 | 27 | 46 | 46 | `S5P_OFFL_L2__NO2____20231007T062238_20231007T080408_30998_03_020500_20231008T224118` |

### 2.2 Dual-Threshold QA Statistics Across Both Spatial Geometries

| Domain & Season | Total Pixels | Pass $\text{QA} > 0.50$ (Count & %) | Mean $\text{NO}_2$ under $\text{QA} > 0.50$ ($\text{mol/m}^2$) | Pass $\text{QA} > 0.75$ (Count & %) | Mean $\text{NO}_2$ under $\text{QA} > 0.75$ ($\text{mol/m}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bounding Box — Winter (Jan 01–14)** | 1,228 | 1,225 (99.76%) | $2.1226 \times 10^{-4} \pm 1.5684 \times 10^{-4}$ | 891 (72.56%) | $1.9488 \times 10^{-4} \pm 1.3653 \times 10^{-4}$ |
| **Strict Polygon — Winter (Jan 01–14)** | 686 | 685 (99.85%) | $2.4203 \times 10^{-4} \pm 1.6757 \times 10^{-4}$ | 500 (72.89%) | $2.1609 \times 10^{-4} \pm 1.3818 \times 10^{-4}$ |
| **Bounding Box — Monsoon (Jul 01–07)** | 622 | 566 (91.00%) | $7.3149 \times 10^{-5} \pm 2.6388 \times 10^{-5}$ | 276 (44.37%) | $6.6884 \times 10^{-5} \pm 2.2717 \times 10^{-5}$ |
| **Strict Polygon — Monsoon (Jul 01–07)** | 363 | 328 (90.36%) | $7.6812 \times 10^{-5} \pm 2.5033 \times 10^{-5}$ | 158 (43.53%) | $7.0790 \times 10^{-5} \pm 2.1597 \times 10^{-5}$ |
| **Bounding Box — Post-Monsoon (Oct 01–07)** | 584 | 584 (100.00%) | $7.3074 \times 10^{-5} \pm 2.9507 \times 10^{-5}$ | 584 (100.00%) | $7.3074 \times 10^{-5} \pm 2.9507 \times 10^{-5}$ |
| **Strict Polygon — Post-Monsoon (Oct 01–07)** | 333 | 333 (100.00%) | $8.0038 \times 10^{-5} \pm 3.0033 \times 10^{-5}$ | 333 (100.00%) | $8.0038 \times 10^{-5} \pm 3.0033 \times 10^{-5}$ |

### 2.3 Scientific Findings & Inconsistency Resolution:
1. **Geometric Containment:** Approximately 56–58% of extracted pixels lie within the administrative polygon boundary of Delhi NCT. The remaining 42–44% lie within the adjacent NCR buffer zone. While retaining the rectangular bounding box is standard practice for spatial modeling (to prevent edge artifacts in CNN/grid interpolation), the report must explicitly distinguish `Bounding Box Domain` from `Strict NCT Polygon Domain`.
2. **Urban Core Gradient:** In all three seasons, mean tropospheric $\text{NO}_2$ inside the strict NCT polygon is **$9.5\%$ to $14.0\%$ higher** than the broader bounding box average. This aligns with concentrated urban vehicular traffic and localized point source emissions.
3. **Temporal Coverage Definition:**
   - **Granule Availability:** 100% of calendar dates had at least one overpassing Sentinel-5P granule.
   - **General Observation Availability ($\text{QA} > 0.50$):** 100% of calendar dates had valid observations.
   - **Strict Clear-Sky Availability ($\text{QA} > 0.75$):** Only **85.7% of dates** in Winter (12/14 days) and **85.7% of dates** in Monsoon (6/7 days) had strict clear-sky retrievals. On Jan 08, Jan 09, and Jul 04, zero pixels reached $\text{QA} > 0.75$. Granule availability must never be conflated with clear-sky observation availability.

---

## 3. Section B: MODIS MAIAC AOD Consistency Audit

### 3.1 Documented MCD19A2 QA Bitmask Rules
In Collection 6.1 `MCD19A2`, the 16-bit `AOD_QA` SDS defines observation quality:
- **Bits 0–2 (Cloud Mask):**
  - `000 (0)`: Undetermined / No Satellite Observation.
  - `001 (1)`: Clear.
  - `010 (2)`: Possibly Cloudy.
  - `011 (3)`: Cloudy.
  - `101 (5)`: Cloud Shadow.
- **Bits 8–11 (AOD Quality Level):**
  - `0000 (0)`: Best Quality retrieval.
  - `0100 (4)`: Moderate Quality.
  - `0101 (5)`: Fill / No Retrieval.

### 3.2 Four-Way Disaggregation of MODIS Pixel Passes

| Period & Domain | Total Passes | Raw Fill Value (`-28672`) | Due to No Swath Coverage (`cloud_mask == 0`) | Due to Cloud / Shadow (`cloud_mask in [2,3,5]`) | Clear-Sky Valid AOD (`cloud_mask == 1`) | Mean Clear AOD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Winter Bbox (14 days)** | 140,220 | 113,022 (80.60%) | 53,049 (37.83%) | 59,973 (42.77%) | 27,198 (19.40%) | $0.800 \pm 0.377$ |
| **Winter NCT Polygon** | 77,625 | 62,525 (80.55%) | 29,325 (37.78%) | 33,200 (42.77%) | 15,100 (19.45%) | $0.807 \pm 0.374$ |
| **Monsoon Bbox (7 days)** | 71,668 | 70,507 (98.38%) | 28,044 (39.13%) | 42,463 (59.25%) | 1,161 (1.62%) | $1.460 \pm 0.548$ |
| **Monsoon NCT Polygon** | 39,675 | 39,415 (99.34%) | 15,525 (39.13%) | 23,890 (60.21%) | 260 (0.66%) | $1.453 \pm 0.563$ |
| **Post-Monsoon Bbox (7 days)** | 71,668 | 33,197 (46.32%) | 30,367 (42.37%) | 2,830 (3.95%) | 38,471 (53.68%) | $0.317 \pm 0.099$ |
| **Post-Monsoon NCT Polygon** | 39,675 | 18,444 (46.49%) | 16,874 (42.53%) | 1,570 (3.96%) | 21,231 (53.51%) | $0.318 \pm 0.099$ |

### 3.3 AOD Units, Scale Factor & Sampling Confounding Analysis
1. **Units & Scale Factor:** Optical Depth at 550 nm is dimensionless ($\tau_{550}$, ratio of radiant flux). Scale factor is `0.001`. Raw integers were read directly without auto-scale truncation, divided by 1000.0, and checked against authentic HDF integers.
2. **Severe Monsoon Sampling Bias:**
   - On July 02, 05, 06, and 07, **zero valid clear-sky pixels existed across the entire Delhi NCT domain** due to solid overcast monsoon clouds.
   - The reported clear-sky AOD of $1.460$ in Monsoon was derived from **only 1.62% of pixels** (and only $0.66\%$ within the NCT polygon) sampled on July 01, 03, and 04.
   - Under relative humidity $>80\%$, ambient aerosols undergo intense **hygroscopic growth**, drastically increasing optical extinction per unit dry mass. In addition, 3D cloud edge scattering inflates optical depth near cloud perimeters.
   - **Conclusion:** It is scientifically invalid to compare Monsoon mean AOD ($1.460$) directly against Post-Monsoon mean AOD ($0.317$) as an indicator of particulate pollution without controlling for hygroscopic swelling and extreme cloud selection bias.

---

## 4. Section C: CPCB Ground Truth Methodology Audit (CRITICAL)

### 4.1 Deconstruction of `aqi_daily_mean`
In `src/acquisition/acquire_ground_observations.py`, `aqi_daily_mean` was computed as:
```python
delhi_2023['aqi_daily_mean'] = delhi_2023[hour_cols].mean(axis=1)
```
- This is the **arithmetic average of available hourly CAAQMS index values** across the 24-hour day.
- Re-audited against raw hourly readings for all 1,040 station-days: the calculation is mathematically pure (discrepancy $= 0.00000000$), with zero extraneous columns included.

### 4.2 Comparison with Official CPCB Daily AQI Protocol
Under CPCB official methodology:
1. Hourly concentrations of monitored pollutants ($PM_{2.5}, PM_{10}, NO_2, SO_2, CO, O_3, NH_3, Pb$) are averaged to produce 24-hour mean concentrations (requiring $\ge 16$ valid hourly concentration readings).
2. For each pollutant, a sub-index $I_p$ is calculated via linear piecewise breakpoint interpolation.
3. The official Daily AQI is the **maximum sub-index**:
   $$\text{Official Daily AQI} = \max(I_{PM2.5}, I_{PM10}, I_{NO2}, I_{SO2}, I_{CO}, I_{O3}, I_{NH3}, I_{Pb})$$
   provided at least 3 pollutants are monitored, including at least one particulate parameter ($PM_{2.5}$ or $PM_{10}$).

**Mathematical Divergence:**
$$\frac{1}{24} \sum_{h=0}^{23} \max_p I_{p, h} \ne \max_p \left( \frac{1}{24} \sum_{h=0}^{23} I_{p, h} \right)$$
Because the maximum operator is convex, by Jensen's inequality the mean of hourly maximums systematically differs from the maximum of 24-hour averages. Extreme early-morning traffic spikes elevate hourly indices to 450–500, pulling the arithmetic daily mean upward even on days when 24-hour average concentrations might fall in the *Poor* or *Very Poor* bracket.

### 4.3 Ground Completeness & Label Eligibility Audit ($\ge 16$ Valid Hours)
- Across 2023 (all 13,386 station-days):
  - **Eligible ($\ge 16$ valid hours):** 12,261 station-days (**91.60%**).
  - **Ineligible ($< 16$ valid hours):** 1,125 station-days (**8.40%**).
- For the audited test periods:
  - **Winter (Jan 01–14):** 505 of 532 station-days (**94.92%**) eligible.
  - **Monsoon (Jul 01–07):** 248 of 254 station-days (**97.64%**) eligible.
  - **Post-Monsoon (Oct 01–07):** 249 of 254 station-days (**98.03%**) eligible.

### 4.4 Temporal Alignment with Afternoon Polar Satellites
Polar-orbiting satellites observe Delhi once daily in the afternoon:
- Sentinel-5P overpass: **~13:30 local time** (~08:00 UTC).
- MODIS Aqua overpass: **~13:30 local time** (~08:00 UTC).

Statistical comparison between 24-hr daily mean AQI and afternoon overpass AQI (`aqi_overpass_mean`, 12:00–14:00):
- Pearson correlation: $r = 0.9165$.
- Spearman correlation: $\rho = 0.9013$.
- **Categorical Classification Mismatch:** **34.31% (4,411 out of 12,855 station-days)** fall into a **different NAQI category**!
- During afternoon hours, strong solar heating drives convective boundary layer deepening ($1,000–1,500\text{ m}$ vs $100–300\text{ m}$ at night), dispersing surface particulates. Consequently, midday ground AQI frequently drops to *Moderate* or *Poor* on days when the 24-hour daily average remains *Very Poor* or *Severe*.
- Training an ML classifier that takes afternoon satellite features to predict 24-hour daily average labels introduces an inherent 34% diurnal mismatch penalty that no satellite feature can resolve.

---

## 5. Section D: Proposed Ground Labeling & Spatial Matching Strategy

To ensure scientific defensibility for future machine learning development without violating project configuration constraints, the following methodology is formally submitted for review:

```
[Satellite Snapshot Features: 12:00-14:00] ──> [Spatial Regridding: 1 km Target Grid]
         │                                                      │
         ▼                                                      ▼
[Temporal Target 1: Overpass AQI (12-14h)]           [Temporal Target 2: 24-hr Mean AQI]
- Ground truth: CPCB 12:00-14:00 CAAQMS             - Ground truth: CPCB 24-hr CAAQMS
- Completeness rule: >= 2 valid hours               - Completeness rule: >= 16 valid hours
- Primary ML Evaluation Benchmark                   - Secondary Regulatory Benchmark
```

### Proposed Rules (For Review & Approval):
1. **Terminology Correction:** Rename `aqi_daily_mean` to `cpcb_station_day_mean_aqi` and reserve "Official CPCB Daily NAQI" strictly for concentrations evaluated via 24-hr maximum sub-index math.
2. **Dual-Target Architecture for ML:**
   - **Target A (Satellite-Synchronous Ground Truth):** `overpass_naqi_category` evaluated during the 12:00–14:00 window. Requires $\ge 2$ valid overpass hours.
   - **Target B (Daily Integrated Reference):** `daily_naqi_category` evaluated from stations meeting the CPCB $\ge 16$-hour completeness rule.
3. **Station-to-Grid Cell Spatial Matching:**
   - Each of the 39 CAAQMS stations will be mapped to its corresponding 1 km target grid cell via point-in-polygon containment.
   - Grid cells containing a monitoring station serve as direct validation anchors.
   - Regional spatial fields will be estimated via Inverse Distance Weighting (IDW) with a maximum radius of $5\text{ km}$, preventing ungrounded extrapolation into rural periphery.
4. **No Code Modification Undertaken:** These proposals are documented here for technical review. No labeling or processing code has been modified.

---

## 6. Section E: Status Matrix & Verification Summary

| Audit Item | Verification Status | Empirical Finding / Resolution |
| :--- | :---: | :--- |
| **Sentinel-5P Granule Count** | **PASS** | 17 Jan, 8 Jul, 8 Oct match CMR records. Swath overlaps explain dual-granule days. |
| **Sentinel-5P Spatial Filtering** | **CORRECTED** | 100% inside rectangular bbox; 56–58% inside strict administrative NCT polygon. |
| **Sentinel-5P Dual-Threshold QA** | **PASS** | $\text{QA} > 0.50$ is 99.8% (Jan), 91.0% (Jul), 100% (Oct); $\text{QA} > 0.75$ is 72.6% (Jan), 44.4% (Jul), 100% (Oct). |
| **Temporal Coverage Distinction** | **PASS** | Granule availability (100%) distinguished from clear-sky observation availability (85.7% in Jan/Jul). |
| **MODIS Fill Value Deconstruction** | **PASS** | Fills separated into no-swath coverage (`cloud_mask == 0`, ~40%) and cloud/fog (`cloud_mask in [2,3,5]`, ~43–59%). |
| **MODIS Scale Factor & Units** | **PASS** | Scale factor `0.001` verified against raw HDF integers without auto-scale truncation. |
| **Monsoon Sampling Confounder** | **PASS** | Monsoon AOD ($1.460$) identified as heavily confounded by 98.4% cloud fill and hygroscopic swelling. |
| **CPCB Calculation Verification** | **PASS** | Row-wise hourly average matches `aqi_daily_mean` to 8 decimal places ($0.00000000$). |
| **CPCB Completeness Rule** | **PASS** | 91.60% of annual station-days meet $\ge 16$-hour rule; 8.40% flagged for exclusion. |
| **CPCB Overpass Divergence** | **PASS** | 34.31% categorical mismatch between 24-hr daily mean and afternoon overpass window quantified. |
| **Causal Language Rectified** | **PASS** | Causal claims replaced with observational associations; confounding factors documented. |
| **Project Boundary Discipline** | **PASS** | No full-year downloads executed, CP3 not started, models not trained, Git HEAD unchanged at `bebf423`. |

---

## 7. Conclusion

This Scientific Consistency Audit establishes clear methodological clarity:
- Remote sensing extraction is verified, scalable, and bandwidth-efficient.
- Optical satellite data gaps during monsoon are authentic physical phenomena, not pipeline errors.
- Ground truth labeling has been rigorously reconciled against official CPCB guidelines and diurnal atmospheric physics.

All work on Stage 1B is complete. Execution is stopped awaiting user review and formal approval.
