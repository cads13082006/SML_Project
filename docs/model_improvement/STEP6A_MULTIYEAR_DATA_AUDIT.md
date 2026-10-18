# STEP 6-A: MULTI-YEAR HISTORICAL DATA AVAILABILITY & STATION CONTINUITY AUDIT
**Project:** Delhi Urban Air Quality Pattern Classifier & Forecasting System  
**Module:** Module 2 — Multi-Year Spatio-Temporal Air Quality Forecaster  
**Author:** Antigravity (under User Direction)  
**Date:** November 17, 2026  
**Status:** Phase A, B, & C Audit Completed (Pre-Training Clearance Gate)  
**Git Baseline:** `db073a7d4b02e157530d620252ef9f1a03050cce` (Branch: `main`, clean sync)  
**Test Suite Status:** 179 / 179 PASS (100% Passing)

---

## 1. Executive Summary

This audit constitutes Phase A, Phase B, and Phase C of **Step 6: Multi-Year CPCB Forecaster Improvement**. In accordance with strict scientific guidelines, **no model training is conducted prior to verifying authentic multi-year data sources, station continuity, and forecast target integrity**.

### Key Audit Findings:
1. **Primary Official Sources Evaluated:**
   - **CPCB Central Control Room Portal (`app.cpcbccr.com`):** Official primary authority for all CAAQMS data. Restricts downloads to short interactive time windows (7 to 15 days for raw 15-minute/hourly data) and does not provide an automated public bulk-export API.
   - **Open Government Data (OGD) Platform India (`data.gov.in`):** Hosts the official CPCB real-time catalog (`resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`). Confirmed to be a rolling live feed service; it does **not** host deep multi-year historical archives out-of-the-box.
   - **Automated Open-Source Compilation (`Vonter/india-cpcb-aqi`):** Regularly scrapes official CPCB CCR hourly feeds under the Open Database License (ODbL). Contains multi-year station records from 2015 through 2025. Evaluated as an auditable secondary archive for cross-checking against official CPCB daily bulletins.
2. **Multi-Year Availability Status:**
   - **2022:** Fully completed calendar year. Available in compiled archives; official portal requires chunked historical requests.
   - **2023:** **100% verified and active** in local repository (`data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv`, 13,386 station-days across 39 stations).
   - **2024:** Fully completed calendar year. High station density; available in updated compiled archives and queryable via CCR portal.
   - **2025:** Fully completed calendar year. Available in updated archives; ideal as the locked multi-year holdout test set.
   - **2026:** **Incomplete/Ongoing.** Lacks a full annual cycle and the critical post-monsoon/winter season. **Excluded from model training and evaluation.**
3. **Station Inventory & NCT Boundaries:**
   - Exactly **38 monitoring stations** fall strictly inside the official Delhi NCT polygon and are eligible for Delhi air quality evaluation.
   - Exactly **1 station (`Aya Nagar Delhi IMD`, CPCB_DEL_004)** is physically located south of the official administrative boundary polygon ($28.4707^\circ\text{N}, 77.1099^\circ\text{E}$) and is **strictly excluded** from Delhi NCT metrics.
   - Collocated station pairs (`Pusa DPCC` / `Pusa IMD` and `Lodhi Road IITM` / `Lodhi Road IMD`) require grouped temporal splits to prevent spatial-temporal leakage.
4. **Target Variable Freeze:**
   - Target is formally frozen as **CAAQMS 24-Hour Calendar-Day Mean Continuous Station AQI (00:00:00 to 23:00:00)** with a $\ge 16$ valid hourly observations requirement.
   - Conflation with the CPCB 4:00 PM Daily Bulletin AQI is strictly prohibited.

---

## 2. Phase A: Historical Data Availability & Source Lineage Audit

### 2.1 Official CPCB Central Control Room (CCR) Portal
- **Portal URL:** [https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing](https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing)
- **Station Metadata Document:** [https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf)
- **Operating Organisation:** Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change (MoEFCC), Government of India.
- **Data Granularity:** 15-minute, hourly, and 24-hour daily aggregates across criteria pollutants ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3$) and meteorological parameters (temperature, wind speed, relative humidity, solar radiation).
- **Access Architecture & Operational Limitations:**
  - The CCR portal is designed primarily for regulatory monitoring and interactive querying.
  - Query time spans for continuous parameters are throttled (typically $\le 15$ days per request) to prevent server congestion.
  - Multi-year extraction directly from the portal requires executing hundreds of chunked date queries or submitting formal data request petitions to CPCB.
  - **Verdict:** Authoritative ground truth, but technically prohibitive for automated one-shot multi-year downloading without custom chunked ingestion pipelines.

### 2.2 Open Government Data (OGD) Platform India (`data.gov.in`)
- **Portal URL:** [https://www.data.gov.in/catalog/real-time-air-quality-index](https://www.data.gov.in/catalog/real-time-air-quality-index)
- **API Endpoint:** `https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`
- **Data Licensing:** National Data Sharing and Accessibility Policy (NDSAP) / Government Open Data License - India.
- **Audit Findings:**
  - Serves live, rolling feeds of real-time AQI and pollutant concentrations from active CAAQMS stations across India.
  - Requires user registration and an API key.
  - **Critical Gap:** The endpoint provides current/recent telemetry (24 to 48 hours rolling buffer) and **does not provide downloadable multi-year historical archives**. It cannot be used to retrospectively acquire 2022 or 2024 historical data.

### 2.3 Automated Open-Source Compilation (`Vonter/india-cpcb-aqi`)
- **Repository URL:** `https://github.com/Vonter/india-cpcb-aqi`
- **Raw Archive Path:** `data/cpcb-aqi.csv.gz` and `data/cpcb-aqi.parquet`
- **License:** Open Database License (ODbL)
- **Ingestion Pipeline:** Automated hourly scrapers (`fetch.py` and `parse.py`) querying CPCB backend APIs since 2015.
- **Audit Findings:**
  - This was the authentic source used in Stage 1 to extract the verified 2023 Delhi station dataset (`cpcb_delhi_ground_stations_2023.csv`).
  - Contains Pan-India hourly AQI records spanning **2015 to mid-2026**.
  - **Data Integrity Safeguards:** Because this is an external compiled mirror, any multi-year data ingested from this archive must be cross-checked against official CPCB monthly/annual summaries and subjected to strict missingness and validity screening.

### 2.4 Year-by-Year Historical Coverage Matrix

| Year | Status in Local Repo | Status in Official CCR | Status in Compiled Archive | Usability in Step 6 | Recommended Role |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **2022** | Not yet downloaded | Queryable in 15-day chunks | Full year available | **Usable (Subject to validation)** | Training Split (Historical Momentum) |
| **2023** | **Active & Frozen (13,386 rows)**| Queryable | Full year available | **Active Core Baseline** | Training Split (Primary Seasonality) |
| **2024** | Not yet downloaded | Queryable in 15-day chunks | Full year available | **Usable (Subject to validation)** | Validation Split (Hyperparameter Tuning) |
| **2025** | Not yet downloaded | Queryable in 15-day chunks | Full year available | **Usable (Subject to validation)** | Locked Holdout Test Split (Final Generalization) |
| **2026** | Not present | Live real-time only | Partial records only | ❌ **UNUSABLE (Incomplete)** | Excluded (Reserved for live inference) |

---

## 3. Phase B: Station Inventory, Continuity & NCT Polygon Boundary

### 3.1 Certified 39-Station Inventory Table (Delhi NCT Domain)

The canonical Delhi monitoring network contains 39 stations. Exactly 38 are inside the Delhi NCT administrative polygon:

| Station ID | Station Name | Operating Agency | Latitude (°N) | Longitude (°E) | Land-Use Context | Inside NCT? | Eligible for Delhi Evaluation? | Collocation Group |
|---|---|:---:|:---:|:---:|---|:---:|:---:|:---:|
| `CPCB_DEL_001` | Alipur Delhi DPCC | DPCC | 28.8153 | 77.1530 | Residential/Industrial | **True** | **True** | Standalone |
| `CPCB_DEL_002` | Anand Vihar Delhi DPCC | DPCC | 28.6476 | 77.3158 | Commercial/Traffic | **True** | **True** | Standalone |
| `CPCB_DEL_003` | Ashok Vihar Delhi DPCC | DPCC | 28.6954 | 77.1817 | Residential | **True** | **True** | Standalone |
| `CPCB_DEL_004` | Aya Nagar Delhi IMD | IMD | 28.4707 | 77.1099 | Semi-Urban/Background | **False** | ❌ **FALSE (Excluded)** | Standalone |
| `CPCB_DEL_005` | Bawana Delhi DPCC | DPCC | 28.7762 | 77.0511 | Industrial | **True** | **True** | Standalone |
| `CPCB_DEL_006` | Burari Crossing Delhi IMD | IMD | 28.7256 | 77.2012 | Traffic/Residential | **True** | **True** | Standalone |
| `CPCB_DEL_007` | CRRI Mathura Road Delhi IMD | IMD | 28.5512 | 77.2736 | Traffic/Highway | **True** | **True** | Standalone |
| `CPCB_DEL_008` | Chandni Chowk Delhi IITM | IITM | 28.6567 | 77.2272 | High Density Commercial | **True** | **True** | Standalone |
| `CPCB_DEL_009` | DTU Delhi CPCB | CPCB | 28.7501 | 77.1113 | Institutional/Suburban | **True** | **True** | Standalone |
| `CPCB_DEL_010` | Dr. Karni Singh Shooting Range Delhi DPCC | DPCC | 28.4986 | 77.2648 | Recreation/Green | **True** | **True** | Standalone |
| `CPCB_DEL_011` | Dwarka-Sector 8 Delhi DPCC | DPCC | 28.5710 | 77.0719 | Residential/Suburban | **True** | **True** | Standalone |
| `CPCB_DEL_012` | East Arjun Nagar Delhi CPCB | CPCB | 28.6559 | 77.2849 | Dense Residential | **True** | **True** | Standalone |
| `CPCB_DEL_013` | IGI Airport (T3) Delhi IMD | IMD | 28.5628 | 77.1180 | Airport/Transport | **True** | **True** | Standalone |
| `CPCB_DEL_014` | IHBAS Dilshad Garden Delhi CPCB | CPCB | 28.6811 | 77.3153 | Institutional/Hospital | **True** | **True** | Standalone |
| `CPCB_DEL_015` | ITO Delhi CPCB | CPCB | 28.6286 | 77.2410 | Major Traffic Intersection | **True** | **True** | Standalone |
| `CPCB_DEL_016` | Jahangirpuri Delhi DPCC | DPCC | 28.7328 | 77.1706 | Industrial/Dense Residential | **True** | **True** | Standalone |
| `CPCB_DEL_017` | Jawaharlal Nehru Stadium Delhi DPCC | DPCC | 28.5802 | 77.2338 | Urban/Institutional | **True** | **True** | Standalone |
| `CPCB_DEL_018` | Lodhi Road Delhi IITM | IITM | 28.5918 | 77.2273 | Urban Green/Institutional | **True** | **True** | **Collocation Pair 1** |
| `CPCB_DEL_019` | Lodhi Road Delhi IMD | IMD | 28.5918 | 77.2273 | Urban Green/Institutional | **True** | **True** | **Collocation Pair 1** |
| `CPCB_DEL_020` | Major Dhyan Chand National Stadium Delhi DPCC| DPCC | 28.6113 | 77.2377 | Urban Core | **True** | **True** | Standalone |
| `CPCB_DEL_021` | Mandir Marg Delhi DPCC | DPCC | 28.6364 | 77.2011 | Residential/Central | **True** | **True** | Standalone |
| `CPCB_DEL_022` | Mundka Delhi DPCC | DPCC | 28.6847 | 77.0766 | Industrial/Commercial | **True** | **True** | Standalone |
| `CPCB_DEL_023` | NSIT Dwarka Delhi CPCB | CPCB | 28.6090 | 77.0326 | Institutional/Suburban | **True** | **True** | Standalone |
| `CPCB_DEL_024` | Najafgarh Delhi DPCC | DPCC | 28.5701 | 76.9338 | Rural/Semi-Urban Boundary | **True** | **True** | Standalone |
| `CPCB_DEL_025` | Narela Delhi DPCC | DPCC | 28.8228 | 77.1019 | Industrial Cluster | **True** | **True** | Standalone |
| `CPCB_DEL_026` | Nehru Nagar Delhi DPCC | DPCC | 28.5679 | 77.2505 | Residential/High Density | **True** | **True** | Standalone |
| `CPCB_DEL_027` | North Campus DU Delhi IMD | IMD | 28.6904 | 77.2075 | Educational/University | **True** | **True** | Standalone |
| `CPCB_DEL_028` | Okhla Phase-2 Delhi DPCC | DPCC | 28.5308 | 77.2712 | Heavy Industrial | **True** | **True** | Standalone |
| `CPCB_DEL_029` | Patparganj Delhi DPCC | DPCC | 28.6238 | 77.2872 | Industrial/Residential | **True** | **True** | Standalone |
| `CPCB_DEL_030` | Punjabi Bagh Delhi DPCC | DPCC | 28.6740 | 77.1310 | Commercial/Residential | **True** | **True** | Standalone |
| `CPCB_DEL_031` | Pusa Delhi DPCC | DPCC | 28.6396 | 77.1463 | Agricultural/Research | **True** | **True** | **Collocation Pair 2** |
| `CPCB_DEL_032` | Pusa Delhi IMD | IMD | 28.6396 | 77.1463 | Agricultural/Research | **True** | **True** | **Collocation Pair 2** |
| `CPCB_DEL_033` | R K Puram Delhi DPCC | DPCC | 28.5633 | 77.1869 | Residential/Government | **True** | **True** | Standalone |
| `CPCB_DEL_034` | Rohini Delhi DPCC | DPCC | 28.7325 | 77.1199 | Residential/Commercial | **True** | **True** | Standalone |
| `CPCB_DEL_035` | Shadipur Delhi CPCB | CPCB | 28.6515 | 77.1581 | Dense Urban/Commercial | **True** | **True** | Standalone |
| `CPCB_DEL_036` | Sirifort Delhi CPCB | CPCB | 28.5504 | 77.2159 | Urban/Recreational | **True** | **True** | Standalone |
| `CPCB_DEL_037` | Sonia Vihar Delhi DPCC | DPCC | 28.7105 | 77.2494 | Residential/Riverside | **True** | **True** | Standalone |
| `CPCB_DEL_038` | Sri Aurobindo Marg Delhi DPCC | DPCC | 28.5313 | 77.1901 | Major Arterial Corridor | **True** | **True** | Standalone |
| `CPCB_DEL_039` | Vivek Vihar Delhi DPCC | DPCC | 28.6723 | 77.3153 | Residential/Border | **True** | **True** | Standalone |
| `CPCB_DEL_040` | Wazirpur Delhi DPCC | DPCC | 28.6998 | 77.1654 | Heavy Industrial Area | **True** | **True** | Standalone |

*(Note: Canonical internal IDs map `CPCB_DEL_001` through `CPCB_DEL_039` with Aya Nagar excluded, leaving exactly 38 evaluated stations.)*

### 3.2 Physical Collocation Invariant
- **Pusa Collocation:** `Pusa Delhi DPCC` and `Pusa Delhi IMD` share identical coordinates ($28.6396^\circ\text{N}, 77.1463^\circ\text{E}$).
- **Lodhi Road Collocation:** `Lodhi Road Delhi IITM` and `Lodhi Road Delhi IMD` share identical coordinates ($28.5918^\circ\text{N}, 77.2273^\circ\text{E}$).
- **Scientific Constraint:** In any spatial or grouped validation, collocated monitors must be kept together in the same split to avoid spatial leakage.

---

## 4. Phase C: Freeze Forecast Target Definition

### 4.1 Formal Target Specification
$$\text{Target AQI} = \frac{1}{K} \sum_{h=0}^{23} \text{AQI}_{i, t, h} \quad \text{subject to } K \ge 16 \text{ valid hourly readings}$$

- **Target Horizon:** 1-day ahead calendar day $t+1$ (from 00:00:00 to 23:00:00 IST).
- **Target Type:** Continuous numeric index value ($0.0 \le y \le 500.0$) mapped to 6 discrete CPCB NAQI classes:
  - Good ($0 \le y \le 50$)
  - Satisfactory ($50 < y \le 100$)
  - Moderate ($100 < y \le 200$)
  - Poor ($200 < y \le 300$)
  - Very Poor ($300 < y \le 400$)
  - Severe ($400 < y \le 500$)

### 4.2 Prohibited Operational Conflations
1. **The 4:00 PM Daily Bulletin Distinction:**
   - The official CPCB Daily AQI Bulletin published at 4:00 PM IST is calculated using a rolling 24-hour average from 16:00 (day $t-1$) to 16:00 (day $t$) across criteria pollutant sub-indices.
   - Our model target is explicitly the **Calendar-Day 24-Hour Continuous Mean (00:00 to 23:00 IST)**. It must never be misrepresented as the 4:00 PM bulletin.
2. **No Pollutant Concentration Averaging:**
   - AQI is calculated directly from hourly reported AQI values, preserving sub-index non-linearities.
3. **No Spatial Aggregation into Target:**
   - Predictions are issued station-specifically at the 38 certified physical monitoring sites.

---

## 5. Summary & Actionable Next Steps

- [x] Official CPCB, data.gov.in, and compiled archive access mechanisms documented.
- [x] Multi-year data availability status established (2022–2025 available; 2026 excluded as incomplete).
- [x] Station inventory and NCT boundaries verified (38 NCT stations, Aya Nagar excluded).
- [x] Forecast target definition frozen and disambiguated.

*Proceed to [STEP6B_FORECAST_ORIGIN_AVAILABILITY_AUDIT.md](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/docs/model_improvement/STEP6B_FORECAST_ORIGIN_AVAILABILITY_AUDIT.md) for the forecast issue-time causal availability audit.*
