# STEP 6F: Multi-Year Data Forensic Reconciliation Audit Report

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT Spatio-Temporal Air Quality Pattern Classifier & CPCB Forecaster)  
**Date:** 2026-11-18  
**Audit Protocol:** **STRICT SCIENTIFIC AUDIT — ZERO MODEL TRAINING / ZERO TUNING / ZERO PROMOTION**  
**Repository Test Suite Status:** **187 / 187 Passing (100% Pass Rate)**  

---

## Executive Summary

This forensic audit was conducted in response to methodological and reporting issues identified in Step 6E. No models have been trained, retrained, tuned, or promoted. All existing models (Option A Spatial Classifier with 69.01% Overall Accuracy and 83.70% Severe Recall; Module 2 Step 4-B Oracle and Step 4-C Operational Forecasters) and production dashboards remain 100% untouched.

### Key Audit Findings:
1. **2023 Count Discrepancy Resolved (100% Accounted For):** The apparent contradiction between canonical 2023 counts (39 stations, 13,386 recorded days, 12,261 valid targets) and the multi-year quality matrix (38 stations, 13,038 recorded days, 12,002 valid targets) is **100.00% explained by the exclusion of a single station: `CPCB_DEL_004` (`Aya Nagar Delhi IMD`)**. Aya Nagar is located outside the Delhi NCT administrative polygon and has 348 recorded days and 259 valid target days. For all 38 inside-NCT stations, the difference between canonical baseline and multi-year reconstruction is **strictly 0**.
2. **Parity Terminology Corrected:** The term "bit-for-bit" was inaccurate because canonical daily targets were stored as IEEE 754 single-precision floats (`float32`), while Pandas computed daily means from integer hourly AQI as double-precision floats (`float64`). 
   - Across all 12,261 valid target days, the maximum absolute difference between `float32` and `float64` is **$0.00001460$ AQI points** (mean difference: $0.00000406$).
   - When cast to the same `float32` format, **12,261 / 12,261 (100.00%) match with exact bitwise equality ($\Delta = 0.00000000$)**.
   - Categorical NAQI classification agreement is **12,261 / 12,261 (100.00%)**.
3. **Data Provenance Clarified:** The source file `cpcb-aqi.parquet` is **NOT a direct download from CPCB's web portal**. It is an open-source, third-party curated archive hosted by GitHub user `Vonter`, parsed from official CPCB CAAQMS reports.
4. **Historical Coverage (2018–2023) Verified:** Locally available data in `cpcb-aqi.parquet` contains 69,030 valid NCT station-days across 38 stations with zero missing months.
5. **2024 & 2025 Explicit Status:** Years 2024 and 2025 are **NOT LOCALLY ACQUIRED AND NOT VALIDATED**. They exist only on GitHub Releases as ~1.5 GB of raw 15-minute pollutant readings without CAAQMS-calculated daily AQI.
6. **Temporal Split Reassessment:** Calling 2023 a "locked untouched test set" is scientifically invalid due to prior experimental exposure in Steps 1–5. Alternative split architectures (such as Expanding Temporal Cross-Validation or holding out 2022 as an untouched evaluation set) are proposed.
7. **Clear Recommendation:** **NO-GO on multi-year model training** until the training split architecture and operational feature set are formally approved.

---

## 1. Resolution of the 2023 Station-Day Count Discrepancy

In Step 6E, two conflicting sets of counts were presented:
- **Canonical Baseline:** 39 stations, 13,386 recorded station-days, 12,261 valid target days.
- **Multi-Year NCT Quality Matrix:** 38 stations, 13,038 recorded station-days, 12,002 valid target days.

### Forensic Station-by-Station Audit
A complete station-by-station reconciliation was executed in `scratch/run_station_reconciliation.py` and saved to `outputs/tables/step6f_2023_station_reconciliation.csv`.

```
========================================================================================
2023 STATION-DAY RECONCILIATION SUMMARY
========================================================================================
Canonical 2023 Total:       13,386 recorded station-days | 12,261 valid daily targets (39 stations)
Multi-Year NCT 2023 Total:  13,038 recorded station-days | 12,002 valid daily targets (38 stations)
----------------------------------------------------------------------------------------
Gross Discrepancy:             348 recorded station-days |    259 valid daily targets ( 1 station)
========================================================================================
Aya Nagar (CPCB_DEL_004):      348 recorded station-days |    259 valid daily targets
Sum of other 38 NCT stations:    0 recorded station-days |      0 valid daily targets
========================================================================================
Unaccounted Discrepancy:         0 recorded station-days |      0 valid daily targets (EXACT ZERO)
========================================================================================
```

### Station Exclusion Details
- **Station ID:** `CPCB_DEL_004`
- **Station Name:** `Aya Nagar Delhi IMD`
- **Agency:** India Meteorological Department (IMD)
- **Coordinates:** $28.4707^\circ\text{N}, 77.1099^\circ\text{E}$
- **Geographic Status:** Outside the official Delhi National Capital Territory (NCT) administrative boundary polygon (`is_inside_nct_polygon == False`).
- **Eligibility Flag:** Strictly ineligible for Delhi NCT spatial classification and forecaster evaluation (`is_eligible_delhi_evaluation == False`).
- **Data in 2023:** 348 recorded station-days, of which 259 met the $\ge 16$ valid hours criterion.

### Row-Level Discrepancy Breakdown
The row-level audit artifact `outputs/tables/step6f_row_discrepancy_audit.csv` classifies all 13,386 canonical rows:

| Audit Classification | Row Count | Percentage | Description |
| :--- | :---: | :---: | :--- |
| `EXACT_PARITY_VERIFIED_F32` | **12,002** | 89.66% | Valid NCT target days; exact bitwise equality under `float32` |
| `BOTH_INVALID_LESS_THAN_16_HOURS` | **1,036** | 7.74% | Recorded NCT days with $< 16$ valid hours; correctly treated as null target in both |
| `AYA_NAGAR_OUTSIDE_NCT_EXCLUDED` | **348** | 2.60% | Aya Nagar records excluded from NCT evaluation (259 valid, 89 invalid) |
| `DISCREPANCY_FLAG` | **0** | **0.00%** | Unexplained discrepancies across all 13,386 rows |
| **Total Canonical Rows** | **13,386** | **100.00%** | Fully reconciled |

**Conclusion:** The discrepancy was entirely an accounting communication error between the 39-station raw dataset and the 38-station NCT-filtered dataset. No data is missing.

---

## 2. Numerical Parity & Precision Analysis

The term "bit-for-bit parity" has been retired. Because datasets stored under different floating-point representations will differ in their least-significant bits, precision and equality metrics must be reported separately:

### Disaggregated Parity Metrics (2023 Validation)

| Verification Dimension | Metric Value | Scope / Denominator | Compliance Status |
| :--- | :---: | :---: | :--- |
| **Exact Key / Row Alignment** | **13,386 / 13,386** | 100.00% | Exact date and station identity match |
| **Exact Valid-Hour Count Equality** | **13,386 / 13,386** | 100.00% | Exact integer count of valid hourly readings |
| **Exact Bitwise Equality (`float32 == float64`)** | 3,341 / 12,261 | 27.25% | Bitwise identical without precision alignment |
| **Maximum Absolute AQI Difference** | **0.00001460** | AQI units | Bounded by IEEE 754 single-precision epsilon ($\approx 1.46 \times 10^{-5}$) |
| **Mean Absolute AQI Difference** | **0.00000406** | AQI units | Bounded by $4.06 \times 10^{-6}$ |
| **Exact Bitwise Equality (`float32 == float32`)** | **12,261 / 12,261** | **100.00%** | Exact IEEE 754 bitwise match when cast to single precision |
| **NAQI Category Classification Match** | **12,261 / 12,261** | **100.00%** | Exact match across all 6 categorical bins |

### Root-Cause of Numerical Epsilon
- In `data/processed/ground_targets/ground_station_targets_daily.parquet`, the column `target_aqi_daily_mean` was serialized as single-precision float (`float32`).
- In `cpcb-aqi.parquet`, hourly readings are stored as `Int64`. When Pandas calculates `.mean(axis=1)`, it computes standard IEEE 754 double precision (`float64`).
- For example, on 2023-01-01 at Alipur (`CPCB_DEL_001`):
  - Canonical (`float32`): $281.73913574$
  - Reconstruction (`float64`): $281.73913043$
  - Difference: $5.31 \times 10^{-6}$ AQI points.
- When the reconstructed series is cast to `float32`, the representation becomes identical on **100.00% of rows**, with a maximum difference of **$0.00000000$**.

---

## 3. Data Provenance & Ingestion Integrity

Transparency regarding data sources is paramount. The following table establishes the provenance chain:

```
[CPCB CAAQMS Continuous Ambient Air Quality Monitoring Stations]
                          │ (Official Government Sensors)
                          ▼
        [Official CPCB CCR / AQI Portal / Bulletins]
   (https://airquality.cpcb.gov.in/dataRepository/)
                          │ (Scraped / Harvested by Independent Researcher)
                          ▼
        [Vonter/india-cpcb-aqi GitHub Repository]
       (Open Database License ODbL 1.0; Curated Archive)
                          │ (Downloaded via Automated Raw URL)
                          ▼
   [UrbanAirQualityPatternClassifier / data/raw/.../cpcb-aqi.parquet]
   (Snappy Parquet, 14.87 MB, SHA-256: 809e2e8cd994509040a269cd87c23603986dca8170489b2af64b0a39308fae40)
```

### Distinction Checklist
1. **Measurement Origin:** Real-world measurements originate from official CAAQMS stations operated by CPCB, DPCC, IMD, and IITM under the Ministry of Environment, Forest and Climate Change (MoEFCC).
2. **Curator Role:** GitHub user `Vonter` is a third-party open-source researcher who automated the collection of CPCB bulletins and restructured them into wide tabular format.
3. **Download Mechanism:** Ingested via direct HTTP GET of the raw repository artifact; it was **not** downloaded directly through CPCB's interactive web form.
4. **Transformations Applied by Repository:**
   - Pivoted 24 hourly timestamps (`00:00:00` to `23:00:00`) into wide columns.
   - Preserved station metadata (Station ID, State, City, Station Name).
   - Serialized into Apache Parquet format using Snappy compression.
5. **Transformations Applied by this Project:**
   - Filtered `City == 'Delhi'`.
   - Excluded `Aya Nagar Delhi IMD` from NCT evaluation.
   - Replaced out-of-range values ($\le 0$ or $> 500$) with NaN.
   - Enforced $\ge 16$ valid hours threshold for daily mean calculation.
   - Binned daily means into standard 6 NAQI categories.

---

## 4. Multi-Year Historical Coverage Audit (2018–2025)

The table below reflects the actual locally verified files and coverage across Delhi NCT stations:

| Calendar Year | Local Verification Status | Source File & Checksum | Active NCT Stations | Recorded Station-Days | Valid Target Days | Annual Completeness | Valid Hourly Readings | Hourly Coverage | Missing Months | Severe Count | Very Poor Count | Poor Count | Moderate Count | Satisfactory Count | Good Count | Mean Delhi AQI |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2018** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 36 | 11,100 | 9,536 | 85.91% | 236,055 | 88.61% | None | 806 | 2,180 | 2,457 | 2,610 | 1,374 | 109 | 232.50 |
| **2019** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 36 | 12,856 | 11,656 | 90.67% | 282,973 | 91.71% | None | 927 | 2,020 | 3,245 | 3,519 | 1,756 | 189 | 220.97 |
| **2020** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 37 | 12,642 | 11,854 | 93.77% | 284,070 | 93.63% | None | 660 | 1,958 | 2,234 | 3,816 | 2,759 | 427 | 193.56 |
| **2021** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 38 | 12,926 | 11,907 | 92.12% | 287,238 | 92.59% | None | 926 | 2,314 | 2,573 | 3,785 | 2,131 | 178 | 215.31 |
| **2022** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 38 | 13,383 | 12,075 | 90.23% | 290,336 | 90.39% | None | 453 | 2,562 | 3,710 | 3,253 | 1,852 | 245 | 218.35 |
| **2023** | **LOCALLY VERIFIED** | `cpcb-aqi.parquet` (`809e2e...`) | 38 | 13,038 | 12,002 | 92.05% | 288,290 | 92.13% | None | 852 | 2,190 | 2,657 | 4,382 | 1,785 | 136 | 213.96 |
| **2024** | **NOT ACQUIRED / NOT VALIDATED** | Remote release (`cpcb-air-quality-2024.parquet`) | Unknown | 0 | 0 | 0.00% | 0 | 0.00% | All | 0 | 0 | 0 | 0 | 0 | 0 | N/A |
| **2025** | **NOT ACQUIRED / NOT VALIDATED** | Remote release (`cpcb-air-quality-2025.parquet`) | Unknown | 0 | 0 | 0.00% | 0 | 0.00% | All | 0 | 0 | 0 | 0 | 0 | 0 | N/A |

### Monthly Completeness Summary (2018–2023)
Detailed in `outputs/tables/step6f_yearly_coverage_audit.csv`:
- Every month from January (M01) to December (M12) contains valid data across all years 2018–2023.
- In 2022, monthly target completeness ranged from **83.3% (August) to 95.9% (November)**.
- In 2023, monthly target completeness ranged from **81.6% (July) to 95.3% (November)**.
- Stubble burning peak periods (October–November) consistently exhibit $> 91\%$ completeness in every historical year.

---

## 5. Audit of Target Calculation & Aggregation Logic

The target calculation was audited to ensure strict conformity with official protocols:

1. **IST Time Zone Interpretation:** Timestamps `00:00:00` to `23:00:00` in the wide parquet correspond to Indian Standard Time (UTC+05:30). A calendar day represents 24 consecutive hours from midnight to 23:59 IST.
2. **Hourly AQI vs Raw Pollutant Mean:** The reconstruction calculates the arithmetic mean of **hourly station AQI values**, matching the exact methodology used by CAAQMS and the CP3C ground target protocol:
   $$\text{target\_aqi\_daily\_mean} = \frac{1}{K} \sum_{k=1}^K \text{AQI}_{k}, \quad K \ge 16$$
   It does **not** average pollutant concentrations prior to AQI conversion.
3. **16-Hour Minimum Rule:** Strictly enforced. If valid hours $K < 16$, the target is set to NaN and `is_valid_daily_target` is set to False.
4. **Duplicate Handling:** Verified that zero duplicate `(Station Name, Date)` keys exist across the 75,945 recorded station-days in 2018–2023.
5. **Threshold Stability:** NAQI categorical bin edges strictly follow CPCB standards: Good ($\le 50$), Satisfactory ($\le 100$), Moderate ($\le 200$), Poor ($\le 300$), Very Poor ($\le 400$), Severe ($> 400$).

---

## 6. Reassessment of Temporal Split & Test Contamination

The user noted that designating 2023 as an "untouched locked test set" is methodologically flawed:
- **Prior Exposure:** The 2023 data was extensively analyzed, tuned, and evaluated in Steps 1, 2, 3, 4, and 5.
- **Informational Leakage:** Even if 2023 is not in the training gradient, model hyperparameter choices, feature sets, and loss functions have already been conditioned on 2023 performance.

### Defensible Temporal Split Options

#### Architecture A: Rolling Multi-Year Temporal Cross-Validation (Expanding Window)
- **Fold 1:** Train 2018–2019 ($N = 21,192$) $\rightarrow$ Test 2020 ($N = 11,854$)
- **Fold 2:** Train 2018–2020 ($N = 33,046$) $\rightarrow$ Test 2021 ($N = 11,907$)
- **Fold 3:** Train 2018–2021 ($N = 44,953$) $\rightarrow$ Test 2022 ($N = 12,075$)
- **Fold 4:** Train 2018–2022 ($N = 57,028$) $\rightarrow$ Benchmark 2023 ($N = 12,002$)
- **Pros:** Completely eliminates reliance on any single year's quirks; evaluates true temporal out-of-sample generalization.
- **Cons:** Computationally heavier; requires serial backtesting.

#### Architecture B: 2022 as Blind Holdout, 2023 as Historical Benchmark
- **Training Set (2018–2021):** $N = 44,953$ valid station-days (**3,319 Severe cases**).
- **Primary Blind Test Set (2022):** $N = 12,075$ valid station-days (**453 Severe cases**).
  - *Note:* 2022 has **never been seen** or optimized against in any previous step of this project.
- **Auxiliary Benchmark (2023):** $N = 12,002$ valid station-days (**852 Severe cases**).
  - *Note:* Used strictly to measure comparative progress against the Step 4-C baseline, with explicit disclosure of familiarity.
- **Pros:** Highly practical; provides an uncontaminated holdout test year (2022) while preserving direct comparability to Step 4-C.

#### Architecture C: True Forward Holdout (2024–2025)
- **Status:** **BLOCKED**.
- Requires downloading ~1.5 GB of raw pollutant files, building an Indian NAQI sub-index engine, and validating against CPCB daily bulletins.

---

## 7. Project Preservation & Recommendation

### Project Integrity Guarantees
- **Option A Spatial Classifier:** Completely preserved (69.01% Overall Accuracy, 83.70% Severe Recall).
- **Module 2 Existing Forecaster:** Preserved in `outputs/models/`.
- **Streamlit Web Application:** Unmodified.
- **Git Repository:** Zero commits, zero pushes. Clean working tree.
- **Test Suite:** **187 / 187 tests passing**.

### Final Recommendation: **NO-GO FOR MODEL TRAINING (PAUSE FOR USER DECISION)**

Model training should remain **paused** until the following decisions are confirmed:
1. **Approval of Temporal Split Architecture:** Decide between **Architecture A** (Expanding Temporal CV across 2018–2023) and **Architecture B** (Train 2018–2021, Blind Test 2022, Benchmark 2023).
2. **Status of 2024–2025 Data:** Confirm whether 2024–2025 should be deferred entirely, or if raw pollutant downloading and NAQI sub-index calculation should be scheduled as a separate future phase.
