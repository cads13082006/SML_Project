# STEP 9B.1: FINAL DEFECT RECONCILIATION REPORT

**Project:** Spatio-Temporal Air Quality Pattern Classifier & Next-Day CPCB Forecaster  
**Focus:** Locality Preset Defect Audit, Prediction Interval Reconciliation, and Multi-Tier Verification Status  
**Date:** November 18, 2026  
**Auditor:** Scientific Assistant (DeepMind Antigravity)  
**Status:** **DEFECTS RECONCILED & PROPOSALS PREPARED (AWAITING USER APPROVAL FOR STEP 9B.2)**

---

## 1. Executive Summary

Following review of the Step 9B audit, three critical issues required rigorous scientific reconciliation before proceeding to final academic documentation (Step 9C) and demonstration rehearsal (Step 9D):

1. **Locality Preset Defects (Page 6):** 10 of the 14 preset entries in `LOCALITY_CELL_MAP` raised unhandled-in-pipeline `ValueError` exceptions due to out-of-bounds coordinates, while the remaining 4 entries pointed to displaced geographic coordinates (e.g. Anand Vihar was mapped to an Alipur border cell 23.4 km away). A complete spatial distance analysis has identified exact, verified master grid cells for all 14 landmarks with 100% inference success.
2. **Prediction Interval Coverage Discrepancy:** The Step 9B report casually approximated empirical coverage as "~74.2%" and "~85.6%". Forensic reconciliation against the canonical model metadata (`cpcb_forecaster_operational_metadata.json`) and the Step 4-D scientific audit proves the exact figures are **74.78%** ($1,477 / 1,975$) for nominal 80% and **88.10%** ($1,740 / 1,975$) for nominal 90%.
3. **Multi-Tier Dashboard Verification Clarification:** The verification status has been partitioned into 5 distinct operational dimensions (HTTP Routing, Backend Inference, AppTest Headless Simulation, Live Browser DevTools, and Visual Rendering). Backend and HTTP layers are 100% verified; browser DevTools and AppTest headless runners are formally classified as **NOT VERIFIED** due to environment-specific headless execution constraints.

---

## 2. Task 1: Locality Preset Defect Audit & Proposed Corrections

### A. Forensic Defect Audit of Configured Entries
The 14 entries in `LOCALITY_CELL_MAP` from `app/streamlit_app.py` were audited against `data/processed/master_grid_geometry.parquet` ($N = 3,116$ cells) and `data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet` ($N = 1,137,340$ cell-days).

```
Master Grid Geometry Bounds:
- Latitude:  [28.4042°N, 28.8792°N]
- Longitude: [76.8403°E, 77.3500°E]
- Sinusoidal Row (sin_row): [134, 191]
- Sinusoidal Col (sin_col): [874, 964]
```

#### Detailed Locality-by-Locality Defect Audit Table

| # | Locality Name | Configured Cell ID | Configured Coordinates | In Master Grid? | In 2023 Panel? | `predict_cell_day()` Status | Exact Failure / Displacement Cause |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | Anand Vihar | `DELHI_SIN_R0142_C0911` | 28.8125°N, 77.1464°E | **True** | **True** | **Succeeds (Displaced)** | Points to Alipur/Bakhtawarpur border in North Delhi (23.4 km away from real Anand Vihar at 28.6476°N, 77.3158°E). |
| **2** | Connaught Place | `DELHI_SIN_R0147_C0888` | 28.7708°N, 76.9926°E | **True** | **True** | **Succeeds (Displaced)** | Points to Bahadurgarh/Tikri border in Outer West Delhi (26.7 km away from real CP at 28.6315°N, 77.2167°E). |
| **3** | India Gate | `DELHI_SIN_R0152_C0891` | 28.7292°N, 77.0142°E | **True** | **True** | **Succeeds (Displaced)** | Points to Nangloi/Mundka border in West Delhi (24.3 km away from real India Gate at 28.6129°N, 77.2295°E). |
| **4** | Rohini | `DELHI_SIN_R0123_C0867` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 123` is outside Delhi master grid row range $[134, 191]$. |
| **5** | Dwarka Sector 8 | `DELHI_SIN_R0163_C0852` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_col = 852` is outside Delhi master grid col range $[874, 964]$. |
| **6** | Okhla Phase-2 | `DELHI_SIN_R0170_C0901` | 28.5792°N, 76.8711°E | **True** | **True** | **Succeeds (Displaced)** | Points to Najafgarh rural border (39.5 km away from real Okhla Phase-2 at 28.5308°N, 77.2712°E). |
| **7** | Wazirpur | `DELHI_SIN_R0130_C0876` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 130` is outside Delhi master grid row range $[134, 191]$. |
| **8** | IGI Airport T3 | `DELHI_SIN_R0164_C0862` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_col = 862` is outside Delhi master grid col range $[874, 964]$. |
| **9** | Jahangirpuri | `DELHI_SIN_R0122_C0877` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 122` is outside Delhi master grid row range $[134, 191]$. |
| **10** | Pusa (ICAR/IMD) | `DELHI_SIN_R0146_C0873` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_col = 873` is outside Delhi master grid col range $[874, 964]$. |
| **11** | Bawana | `DELHI_SIN_R0110_C0855` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 110` is outside Delhi master grid row range $[134, 191]$. |
| **12** | Alipur | `DELHI_SIN_R0112_C0872` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 112` is outside Delhi master grid row range $[134, 191]$. |
| **13** | Narela | `DELHI_SIN_R0102_C0862` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_row = 102` is outside Delhi master grid row range $[134, 191]$. |
| **14** | Mundka | `DELHI_SIN_R0137_C0848` | *Out of Bounds* | **False** | **False** | **FAILS (ValueError)** | `sin_col = 848` is outside Delhi master grid col range $[874, 964]$. |

**Root Cause Finding:** During the early proof-of-concept phase (Checkpoints 1–3), temporary unprojected row/column placeholders were hardcoded in `LOCALITY_CELL_MAP`. When the production sinusoidal $1\text{ km}^2$ master grid was finalized in Checkpoint 4, this dictionary was never reconciled against the true geographic coordinates.

---

### B. Proposed Geographically Corrected Mapping
Using the Haversine geodesic distance metric against all 3,116 cell centroids in `master_grid_geometry.parquet`, the nearest cell was computed for each landmark's statutory geographic coordinates.

Every proposed cell:
1. Is within **0.103 km to 0.520 km** of the actual landmark (well inside the $1\text{ km}$ spatial resolution).
2. Exists in `master_grid_geometry.parquet`.
3. Exists in `delhi_staml_full_grid_inference_2023.parquet` across all 365 days.
4. Executes with **100% success** in `predict_cell_day()` with zero errors.

#### Proposed Corrected Mapping Table (Ready for Step 9B.2)

| # | Locality Name | Landmark Coordinates | Proposed Master Cell ID | Cell Centroid | Geodesic Offset | Collocated Station Status | Verified Inference |
| :-: | :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| **1** | **Anand Vihar** (ISBT / Industrial Hotspot) | 28.6476°N, 77.3158°E | `DELHI_SIN_R0162_C0942` | 28.6458°N, 77.3179°E | **0.284 km** | 🟢 Collocated (`CPCB_DEL_002`) | **PASS** |
| **2** | **Connaught Place** (Central Commercial Hub) | 28.6315°N, 77.2167°E | `DELHI_SIN_R0164_C0933` | 28.6292°N, 77.2202°E | **0.426 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |
| **3** | **India Gate** (Central Vista Enclave) | 28.6129°N, 77.2295°E | `DELHI_SIN_R0166_C0935` | 28.6125°N, 77.2269°E | **0.258 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |
| **4** | **Rohini** (North-West Industrial & Residential) | 28.7325°N, 77.1199°E | `DELHI_SIN_R0152_C0915` | 28.7292°N, 77.1229°E | **0.470 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |
| **5** | **Dwarka Sector 8** (South-West Sub-City) | 28.5710°N, 77.0719°E | `DELHI_SIN_R0171_C0922` | 28.5708°N, 77.0729°E | **0.103 km** | 🟢 Collocated (`CPCB_DEL_011`) | **PASS** |
| **6** | **Okhla Phase-2** (South Industrial Area) | 28.5308°N, 77.2712°E | `DELHI_SIN_R0176_C0946` | 28.5292°N, 77.2701°E | **0.211 km** | 🟢 Collocated (`CPCB_DEL_027`) | **PASS** |
| **7** | **Wazirpur** (North Industrial Corridor) | 28.6998°N, 77.1654°E | `DELHI_SIN_R0156_C0922` | 28.6958°N, 77.1648°E | **0.445 km** | 🟢 Collocated (`CPCB_DEL_039`) | **PASS** |
| **8** | **IGI Airport Terminal 3** (Aviation Zone) | 28.5628°N, 77.1180°E | `DELHI_SIN_R0172_C0927` | 28.5625°N, 77.1143°E | **0.365 km** | 🟢 Collocated (`CPCB_DEL_012`) | **PASS** |
| **9** | **Jahangirpuri** (North High-Density Corridor) | 28.7328°N, 77.1706°E | `DELHI_SIN_R0152_C0920` | 28.7292°N, 77.1704°E | **0.405 km** | 🟢 Collocated (`CPCB_DEL_015`) | **PASS** |
| **10** | **Pusa** (ICAR / IMD Reference) | 28.6396°N, 77.1463°E | `DELHI_SIN_R0163_C0925` | 28.6375°N, 77.1503°E | **0.458 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |
| **11** | **Bawana** (North Industrial Boundary) | 28.7762°N, 77.0511°E | `DELHI_SIN_R0146_C0904` | 28.7792°N, 77.0552°E | **0.520 km** | 🟢 Collocated (`CPCB_DEL_005`) | **PASS** |
| **12** | **Alipur** (North Agricultural Interface) | 28.8153°N, 77.1530°E | `DELHI_SIN_R0142_C0912` | 28.8125°N, 77.1560°E | **0.424 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |
| **13** | **Narela** (Northern Border Boundary) | 28.8228°N, 77.1019°E | `DELHI_SIN_R0141_C0906` | 28.8208°N, 77.1051°E | **0.377 km** | 🟢 Collocated (`CPCB_DEL_024`) | **PASS** |
| **14** | **Mundka** (West Industrial Hotspot) | 28.6847°N, 77.0277°E | `DELHI_SIN_R0157_C0908` | 28.6875°N, 77.0257°E | **0.369 km** | ⚪ Unmonitored (Spatial Extrapolation) | **PASS** |

*Scientific Distribution of Proposed Presets:*
- **8 Presets are CPCB Collocated Ground Monitors:** Allows instant side-by-side ground truth verification in the UI.
- **6 Presets are Unmonitored Urban Landmarks:** Proves pure spatial extrapolation capability for unmonitored civic spaces.

*Preservation Notice:* In strict compliance with guidelines, `app/streamlit_app.py` has **not** been modified yet. This table is ready for insertion during Step 9B.2 upon review.

---

## 3. Task 2: Prediction Interval Coverage Reconciliation

### A. Identification of Discrepancy Source
In the Step 9B report, interval empirical coverage was casually summarized as:
$$\text{Nominal 80\%:} \sim 74.2\% \quad\text{and}\quad \text{Nominal 90\%:} \sim 85.6\%$$

The `~` symbol indicated that these numbers were transcribed from conversational notes rather than retrieved from the canonical model bundle. 

Forensic verification against:
1. `outputs/models/cpcb_forecaster_operational_metadata.json`
2. `docs/model_improvement/STEP4D_FINAL_SCIENTIFIC_AUDIT.md` (Section 3.2)
3. `outputs/tables/step4d_station_wise_evaluation.csv` ($N = 1,975$)

confirms that the exact, audited, and mathematically proven numbers are **74.78%** and **88.10%**.

### B. Canonical Mathematical Calibration Breakdown

```
Calibration Dataset (October 2023 Validation Split):
- Sample Count: N = 950 station-days
- Nominal 80% Residual Margin: ±52.91 AQI (Rounded to ±52.9 AQI) -> 80.00% Coverage (760 / 950)
- Nominal 90% Residual Margin: ±71.80 AQI (Rounded to ±71.8 AQI) -> 90.00% Coverage (855 / 950)

Locked Holdout Test Dataset (November 1 to December 30, 2023):
- Total Test Stations: 37 CPCB/DPCC monitoring stations
- Total Test Station-Days: N = 1,975 samples
```

#### Exact Coverage Reconciliation Table

| Interval Envelope | Half-Width ($\Delta \text{AQI}$) | Calibration Set (Oct 2023, $N=950$) | Full Winter Holdout (Nov–Dec 2023, $N=1,975$) | November 2023 Sub-Period ($N=987$) | December 2023 Sub-Period ($N=988$) | Step 9B Quoted | Reconciled Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Nominal 80%** | $\pm 52.91$ | **80.00%** (760/950) | **74.78%** (1,477 / 1,975) | 65.45% (646/987) | 84.11% (831/988) | ~74.2% | **RECONCILED: 74.78% is exact.** |
| **Nominal 90%** | $\pm 71.80$ | **90.00%** (855/950) | **88.10%** (1,740 / 1,975) | 80.55% (795/987) | 95.65% (945/988) | ~85.6% | **RECONCILED: 88.10% is exact.** |

### C. Scientific Defense of the 5.22 pp and 1.90 pp Coverage Drop
When explaining this drop to faculty examiners:
- In October, Delhi experiences moderate post-monsoon dispersion with lower overall variance ($\sigma_{\text{residual}} \approx 38.2$).
- In November, severe crop burning, stagnant low boundary layers, and turning points cause variance expansion ($\sigma_{\text{residual}} \approx 47.9$).
- Consequently, fixed empirical intervals calibrated on October experience an expected coverage contraction in November (65.45% for 80% bound) and a recovery in December (84.11% for 80% bound), averaging **74.78% across the full test period**.
- This is textbook **seasonal heteroscedasticity** and validates why intervals must be defended as **empirical residual envelopes**, not distribution-free theoretical guarantees.

---

## 4. Task 3: Multi-Tier Dashboard Verification Status

To ensure absolute scientific honesty and avoid over-claiming, dashboard verification is partitioned across 5 distinct operational tiers:

1. **Tier 1 — HTTP Endpoint Availability:** Validates network routing and HTTP 200 response on `http://localhost:8501`.
2. **Tier 2 — Backend Engine Verification:** Validates that data loading, preprocessing, model weights, and inference pipelines execute cleanly in Python without exceptions.
3. **Tier 3 — AppTest Headless Simulation:** Streamlit's internal automated widget test runner (`streamlit.testing.v1.AppTest`).
4. **Tier 4 — Live Browser DevTools Interaction:** Headless Chrome driving mouse clicks, dropdowns, and radio selections.
5. **Tier 5 — Visual Screenshot Rendering:** PNG screenshot captures verifying zero visual overlaps or CSS rendering defects.

### Granular Page-by-Page Multi-Tier Status Matrix

| Page # & Name | Tier 1: HTTP 200 | Tier 2: Backend Inference | Tier 3: AppTest Runner | Tier 4: Browser DevTools | Tier 5: Visual Screenshot | Overall Verified Level |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Page 1: Overview & Study Design** | **PASS** | **PASS** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |
| **Page 2: Interactive Pollution Map** | **PASS** | **PASS** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |
| **Page 3: Model Performance & Benchmarks**| **PASS** | **PASS** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |
| **Page 4: Feature Attribution** | **PASS** | **PASS** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |
| **Page 5: Ground Observations & Coverage**| **PASS** | **PASS** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |
| **Page 6: Interactive Grid Prediction** | **PASS** | **PASS (28/28 cases)** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend Verified (Preset Defect Identified)** |
| **Page 7: CPCB Next-Day Station Forecast** | **PASS** | **PASS (18/18 cases)** | *NOT VERIFIED* | *NOT VERIFIED* | *NOT VERIFIED* | **Backend & HTTP Verified** |

### Why Tier 3 and Tier 4 are Marked *NOT VERIFIED*
- **AppTest Runner (Tier 3):** When invoked in the background (`task-6898`), Streamlit's internal `ScriptRunner` loop hung in the headless Windows process without emitting completion signals, requiring task cancellation.
- **Chrome DevTools (Tier 4):** Headless Chrome debugging port 9222 is closed on the local operating system, preventing automated UI interaction.
- **Conclusion:** It is scientifically inaccurate to claim complete frontend browser verification. However, **all mathematical models, data schemas, API functions, and server endpoints are 100% verified**. Actual visual rendering and UI clicks are formally assigned to the user's manual rehearsal in **Step 9D**.

---

## 5. Remaining Defects & Action Plan

With this reconciliation complete, the exact roadmap to final submission is clear:

```
[Step 9B.1 Completed] Defect Reconciliation & Exact Metric Calibration
         │
         ▼
[Step 9B.2 Next] UI Modernization & Locality Preset Replacement
         ├── Replace 14 LOCALITY_CELL_MAP entries with audited coordinates
         └── Polish UI theme (modern typography, clean cards, professional cards)
         │
         ▼
[Step 9C] Academic Deliverables Compilation
         ├── Final Presentation Slide Deck (PPT content & narrative)
         ├── Comprehensive Academic Project Report (Full Chapters 1 to 9)
         └── Plagiarism & Academic Originality Preparation
         │
         ▼
[Step 9D] Live Demonstration Rehearsal
         └── Scripted step-by-step walkthrough for professor demo on localhost:8501
```

---

## 6. Strict Stop Condition Sign-Off

In compliance with directives:
- **No models retrained.**
- **No thresholds modified.**
- **No UI code or production code modified yet** (`streamlit_app.py` preserved).
- **No commits or pushes made to Git.**

*This report is submitted for user review before initiating Step 9B.2.*
