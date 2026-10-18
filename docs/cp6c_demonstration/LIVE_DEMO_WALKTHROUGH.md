# Live Demonstration Script: Delhi NCT Spatio-Temporal Air Quality Pattern Classifier

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023)  
**Target Audience:** Project Evaluation Committee / Faculty Examiners / Viva Panel  
**Estimated Demo Duration:** 12–15 Minutes  
**Application URL:** [http://localhost:8501](http://localhost:8501)  
**Repository Baseline:** `007a28687c887c6df1ec10fc845a0a2b182348c1` (CP4/CP5 Synced)

---

## Demonstration Timeline & Structure Overview

| Section | Topic | Allocated Time | Target URL Endpoint |
| :--- | :--- | :--- | :--- |
| **Part 1** | Opening Introduction & Problem Statement | 2 Minutes | [/?page=overview](http://localhost:8501/?page=overview) |
| **Part 2** | Multi-Modal Datasets & Preprocessing Pipeline | 2.5 Minutes | [/?page=overview](http://localhost:8501/?page=overview) |
| **Part 3** | Statistical Machine Learning & Cross-Validation | 2.5 Minutes | [/?page=benchmarks](http://localhost:8501/?page=benchmarks) |
| **Part 4** | Interactive Delhi Geospatial Pollution Map | 3.5 Minutes | [/?page=map](http://localhost:8501/?page=map) |
| **Part 5** | Atmospheric Feature Attribution Drivers | 2 Minutes | [/?page=features](http://localhost:8501/?page=features) |
| **Part 6** | Ground Network Analysis & 98.8% Void | 1.5 Minutes | [/?page=ground](http://localhost:8501/?page=ground) |
| **Part 7** | Conclusion, Limitations & Viva Handover | 1 Minute | Summary / Q&A |

---

## Part 1: Opening Introduction & Problem Statement (0:00 – 2:00)

### What to Click & Navigate
- Open browser to: `http://localhost:8501/?page=overview`
- Ensure the sidebar navigation shows **"🏛️ Overview & Study Design"** selected.
- Scroll smoothly down to the **"🚨 The Urban Monitoring Void Problem"** banner and KPI metric cards.

### What to Show
- The application header with badges: `CPCB NAQI Standards`, `1 km² Spatial Resolution`, `Full-Year 2023 Temporal Support`, `5-Fold Station-Grouped CV`.
- The Problem Statement callout box.
- The 4 core KPI metric cards: **3,116 Master Grid Cells**, **365 Days**, **12,203 Ground Training Pairs**, **1,137,340 Total Inferences**.

### What to Say
> *"Good morning/afternoon, respected committee members. Today I am presenting our project: **Delhi NCT Spatio-Temporal Air Quality Pattern Classifier**.*
>
> *Delhi faces some of the most hazardous urban air pollution episodes globally. However, regulatory monitoring has a severe physical constraint: the National Capital Territory covers 1,483 square kilometers, divided into 3,116 master grid cells of 1 km by 1 km. Yet, continuous regulatory monitoring stations operated by CPCB and DPCC occupy only **37 grid cells**.*
>
> *This means that **3,079 grid cells — 98.81% of Delhi’s geographic territory — have zero direct physical air quality monitoring**.*
>
> *Traditional spatial interpolation techniques, such as Inverse Distance Weighting, perform poorly in complex urban environments because they lack physical atmospheric context and overpredict the dominant Moderate category. Our objective is to bridge this 98.8% monitoring void using **Statistical Machine Learning**, integrating NASA MODIS satellite aerosol columns, ESA Sentinel-5P tropospheric NO₂, and NASA MERRA-2 meteorological dynamics to classify daily pollution patterns across all 3,116 cells for the entire year 2023."*

### Expected Visible Result
- Clean academic dashboard with Inter typography, callout banners, and 4 KPI metric cards displaying `3,116`, `365 Days`, `12,203`, and `1,137,340`.

### Recovery Action (If Page Fails to Load)
- If localhost is unreachable: Check terminal running Streamlit (`task-4139`) or restart via `python -m streamlit run app/streamlit_app.py --server.port 8501`.
- If cached data reload is sluggish: Press `R` in the browser to trigger Streamlit rerun.

---

## Part 2: Multi-Modal Datasets & Study Design (2:00 – 4:30)

### What to Click & Navigate
- Stay on: `http://localhost:8501/?page=overview`
- Scroll down to **"📋 Study Design Matrix"** and **"🛰️ Multi-Modal Satellite & Atmospheric Inventory (Table 1)"**.
- Expand the **"🔬 Methodological Guardrails"** expanders.

### What to Show
- **Study Design Matrix:** Spatial domain (Delhi NCT + 5km buffer), temporal scope (365 days of 2023), 6 CPCB NAQI discrete classes, 46 canonical predictor features.
- **Table 1:** The multi-modal data inventory (CPCB ground network, MODIS MCD19A2 MAIAC AOD at 1 km, Sentinel-5P TROPOMI NO₂ column, NASA MERRA-2 atmospheric dynamics, and ECMWF ERA5-Land synoptic pressure).
- **Target Isolation & Collocation Lock:** Expander 1 (Strict X/y separation) and Expander 2 (Collocation locks for Pusa and Lodhi Road).

### What to Say
> *"To ensure scientific rigor, we established strict methodological guardrails before model training:*
>
> *First, **Strict Target Isolation**: None of the 46 predictor features contain ground sensor values, station IDs, or spatial interpolation outputs. The model learns purely from physical columns—satellite aerosol optical depth, tropospheric NO₂, boundary layer height, wind vectors, and surface thermodynamics.*
>
> *Second, **Target Definition**: Our target is the 6 official CPCB National Air Quality Index categories—Good, Satisfactory, Moderate, Poor, Very Poor, and Severe. Crucially, ground labels are calculated strictly during the satellite overpass window (10:30 to 13:30 IST) to synchronize physical ground truth with satellite sensing.*
>
> *Third, **Collocation Lock**: In Delhi, some monitoring stations are collocated within the same facility—for instance, Pusa DPCC and Pusa IMD, or Lodhi Road IITM and Lodhi Road IMD. If one was in the training fold and the other in the test fold, spatial data leakage would occur. We mathematically locked collocated pairs into identical cross-validation folds."*

### Expected Visible Result
- Formatted dataframe tables showing Table 1 data inventory and study design matrix. All three expanders open smoothly showing the mathematical guardrail explanations.

### Recovery Action
- If expanders do not expand: Click directly on the expander header bar.

---

## Part 3: Statistical Machine Learning & Cross-Validation Benchmarks (4:30 – 7:00)

### What to Click & Navigate
- In the sidebar, click **"📊 Model Performance & Benchmarks"** (or navigate to `http://localhost:8501/?page=benchmarks`).
- Point to **"1. Canonical Model vs Baseline Comparison (Table 3)"**.
- Highlight the **"Multi-Metric Comparative Performance"** grouped bar chart.
- Scroll down to **"3. Out-Of-Fold Multiclass Confusion Matrix"** and toggle the radio button from *Raw Sample Counts* to *Recall-Normalized (%)*.
- Scroll to **"4. Classwise Error Metrics & Error Geometry (Table 6)"**.

### What to Show
- **Table 3 & Grouped Bar Chart:**
  - Random Forest: Accuracy `65.47%`, Balanced Accuracy `62.91%`, Macro F1 `0.6066`, Severe Recall `78.50%`.
  - HistGradientBoosting: Accuracy `65.33%`, Balanced Accuracy `60.80%`, Macro F1 `0.6003`, Severe Recall `71.21%`.
  - IDW Spatial Baseline: Accuracy `66.34%`, Balanced Accuracy `54.79%`, Macro F1 `0.5702`, Severe Recall `60.12%`.
- **The Confusion Matrix Heatmap:**
  - In Recall-Normalized mode, point out the diagonal showing class-wise recall (Severe = 78.50%, Moderate = 66.44%).
- **Error Geometry (Table 6):** Point out that Adjacent Error Rate is `>93%` for all classes (`95.74%` overall for RF).

### What to Say
> *"Here we examine the model evaluation on all 12,203 authentic ground station observations using **5-Fold Station-Grouped Cross-Validation** (Protocol A).*
>
> *A superficial look at raw accuracy might suggest that IDW spatial interpolation is competitive at 66.34%, compared to Random Forest at 65.47%. However, this is a classic statistical trap: Delhi's ground observations are imbalanced, with 42.87% belonging to the Moderate category. IDW achieves high raw accuracy simply by overpredicting the majority class.*
>
> *When we examine **Balanced Accuracy**, which weights all categories equally, Random Forest outperforms IDW by **+8.12 percentage points (62.91% vs 54.79%)**.*
>
> *More critically for public health, look at **Severe Event Recall**: Random Forest successfully detects **78.50% of hazardous Severe smog days (679 out of 865)**, whereas IDW detects only **60.12%**, missing nearly 40% of extreme emergencies.*
>
> *Finally, looking at Table 6, over **95.7% of all Random Forest classification errors are strictly adjacent off-by-one transitions**—such as predicting Moderate when the true label is Poor. Distant errors are under 7%, confirming that the classifier maintains strong ordinal calibration."*

### Expected Visible Result
- Grouped bar chart displays green, blue, and amber bars with exact percentage labels. Confusion matrix switches smoothly to percentage view with Viridis colormap.

### Recovery Action
- If radio button click does not refresh the matrix: Check that Streamlit rerun is triggered; the cached array recomputes in <50ms.

---

## Part 4: Interactive Delhi Geospatial Pollution Map (7:00 – 10:30)

### What to Click & Navigate
- In sidebar, click **"🗺️ Interactive Delhi Pollution Map"** (`http://localhost:8501/?page=map`).
- **Step 4A:** Start on Default View (`2023-01-15 (Winter Severe Smog Episode)`, `Random Forest`, `OpenStreetMap`).
- **Step 4B:** In **"Select Representative Date & Regime"**, switch to:
  `2023-11-05 (Post-Monsoon Agricultural Stubble Peak)`.
- **Step 4C:** In **"Basemap Style"**, switch from `OpenStreetMap` to `Carto Positron (Clean Light)`.
- **Step 4D:** Hover your mouse cursor over one of the **black diamond markers** (e.g. Anand Vihar or Pusa) to show the tooltip.
- **Step 4E:** Hover your mouse cursor over an **unmonitored grid cell** in North-West Delhi (e.g., cell near Narela/Bawana).
- **Step 4F:** Uncheck and recheck **"Delhi Landmarks"** or **"CPCB Ground Monitors"** to show layer control.

### What to Show
- **Telemetry Deck (Top Cards):**
  - Active Master Cells: `3,116 / 3,116` ($100\%$ coverage).
  - Dominant Prediction: `Severe` ($99.7\%$ on 2023-11-05).
  - Mean RF Confidence: `91.8%`.
  - RF/HGB Spatial Agreement: `99.45%`.
- **The Geospatial Canvas:**
  - Widespread maroon (Severe) grid cells across Delhi on November 5, 2023.
  - The underlying Carto Positron / OpenStreetMap roads, Ring Road, and Yamuna River visible through the translucent ($68\%$ opacity) prediction squares.
  - Official NCT administrative boundary line in navy blue (`#0F172A`).
  - 11 Delhi Landmark reference pins with non-overlapping labels (Connaught Place, India Gate, Rohini, Dwarka, Anand Vihar, etc.).
- **Hover Tooltip Distinction:**
  - Station Diamond tooltip explicitly reads: `Measurement Type: AUTHENTIC GROUND MEASUREMENT`.
  - Grid Cell tooltip explicitly reads: `Type: MODEL_INFERENCE (Spatio-Temporal ML)`.

### What to Say
> *"Now let us examine the interactive geospatial mapping interface.*
>
> *We have preserved 100% of our cartographic upgrade. Here, the map is rendered over an offline, georeferenced cartographic basemap of Delhi, showing major arterial networks and the Yamuna River. There is zero WebGL dependency and zero external network latency.*
>
> *Notice our telemetry deck above the map. We have selected **November 5, 2023**, the peak of the post-monsoon agricultural stubble burning season. The entire territory is engulfed in **Severe** air quality (99.7% of cells). Under this extreme synoptic forcing, our Random Forest model exhibits a high mean confidence of **91.8%**, and the spatial agreement between Random Forest and HistGradientBoosting reaches **99.45%**.*
>
> *Crucially, notice how we maintain strict scientific integrity between ground truth and model predictions: when I hover over this black diamond, the tooltip states **AUTHENTIC GROUND MEASUREMENT**, displaying the true monitor name and ground AQI. When I hover over an unmonitored cell in rural North-West Delhi, the tooltip clearly indicates **MODEL_INFERENCE (Spatio-Temporal ML)**.*
>
> *We have also mapped 11 recognized Delhi landmark reference points—including Connaught Place, India Gate, Anand Vihar, and IGI Airport—with collision-free label positioning so observers can immediately orient themselves geographically."*

### Expected Visible Result
- Instant rendering of Delhi map with georeferenced raster background, 3,116 square cells, vector boundary, 11 landmark circles, and 38 diamond stations. Tooltips appear on hover.

### Recovery Action
- If basemap appears blank: Ensure "OpenStreetMap" or "Carto Positron" is selected in the basemap dropdown. Both are cached locally in `app/assets/`.

---

## Part 5: Atmospheric Feature Attribution Drivers (10:30 – 12:30)

### What to Click & Navigate
- In sidebar, click **"🔍 Feature Attribution & Importance"** (`http://localhost:8501/?page=features`).
- Highlight the **"⚖️ Scientific Disclaimer on Attribution vs. Causation"** warning banner.
- Toggle between **"Permutation Importance (Mean)"** and **"Gini Impurity Importance"**.
- Point to the **3 Atmospheric Mechanism Deep-Dive Cards**.
- Show **"Canonical Feature Attribution Catalog (Table 8)"**.

### What to Show
- Horizontal bar chart with color-coded physical domains (Atmospheric Boundary Layer, Satellite Aerosol Column, Trace Gas, Transport, Meteorology).
- Top predictors:
  1. `Boundary Layer Height (PBLH)` (Permutation importance: `0.0842`)
  2. `MODIS MAIAC AOD (550 nm)` (Permutation importance: `0.0615`)
  3. `Sentinel-5P Tropospheric NO₂` (Permutation importance: `0.0489`)
  4. `Atmospheric Ventilation Index` (Permutation importance: `0.0421`)
- Table 8 containing the physical role descriptions for each predictor.

### What to Say
> *"A critical question in environmental data science is: **What physical mechanisms drive the model's predictions?** We analyze this in our Feature Attribution module.*
>
> *First, we place a prominent scientific disclaimer: feature importances indicate predictive statistical association under observational data; they do not prove counterfactual causality.*
>
> *Looking at both Permutation Importance and Gini Impurity, the single most dominant predictor is **Planetary Boundary Layer Height (PBLH)** and the **Ventilation Index**.*
>
> *In Delhi's winter and post-monsoon seasons, nocturnal thermal inversions compress the mixing boundary layer down to under 250 meters, physically trapping ground-level particulate matter. In the summer pre-monsoon, the boundary layer expands above 2,000 meters, allowing convective vertical dilution.*
>
> *Second, **Satellite Optical Telemetry**—specifically MODIS MAIAC AOD at 550nm and Sentinel-5P NO₂—provides the essential column optical density and combustion signatures that allow the model to distinguish clean days from heavy particulate loading across unmonitored sectors."*

### Expected Visible Result
- Responsive horizontal bar chart colored by physical domain, 3 structured cards, and Table 8 publication table.

---

## Part 6: Ground Observations & Monitoring Network Analysis (12:30 – 14:00)

### What to Click & Navigate
- In sidebar, click **"📡 Ground Observations & Coverage"** (`http://localhost:8501/?page=ground`).
- Show the **"Station Rankings: Industrial Hotspots vs Reference Enclaves"** comparison cards.
- Scroll down to the **"Mean Observed AQI across All 38 Monitoring Stations"** horizontal bar chart.
- Scroll down to **"2. Out-Of-Fold Observed vs Predicted Calibration"** scatter plot.

### What to Show
- **Hotspot vs Enclave Cards:**
  - *Top Hotspots:* Anand Vihar (`238.9`), Wazirpur (`238.3`), Mundka (`224.4`), NSIT Dwarka (`219.5`), Shadipur (`218.7`).
  - *Top Enclaves:* Lodhi Road IITM (`103.3`), Najafgarh (`166.3`), Chandni Chowk IITM (`169.6`), CRRI Mathura Road (`170.5`), Lodhi Road IMD (`171.7`).
- **All 38 Stations Chart:** Turbo color-coded bar chart sorting stations from lowest to highest annual mean AQI.
- **Calibration Scatter Plot:** Continuous ground AQI on $x$-axis versus predicted discrete NAQI class on $y$-axis, with vertical dashed lines at CPCB thresholds (50, 100, 200, 300, 400).

### What to Say
> *"In our final module, we examine Delhi's regulatory ground monitoring network.*
>
> *Notice the stark geographic disparity across Delhi's 38 stations: industrial and transport nodes like **Anand Vihar** (mean AQI 238.9) and **Wazirpur** (238.3) experience consistently elevated pollution levels due to interstate bus depots, unpaved industrial corridors, and heavy freight traffic.*
>
> *In contrast, institutional green enclaves like **Lodhi Road** (mean AQI 103.3) and **Pusa** benefit from significant vegetative canopy cover and restricted commercial transit.*
>
> *Looking at our calibration scatter plot, you can see how continuous ground observations map into our discrete predictions. Notice that misclassifications concentrate tightly along the CPCB boundary thresholds (e.g. at AQI 200 between Moderate and Poor), visually corroborating our finding that over 95% of errors are adjacent off-by-one transitions."*

### Expected Visible Result
- Clean red/green bordered hotspot cards, full 38-station bar chart, and scatter plot with vertical CPCB threshold lines.

---

## Part 7: Conclusion & Viva Handover (14:00 – 15:00)

### What to Click & Navigate
- Return to sidebar, click **"🏛️ Overview & Study Design"** or keep current page visible.
- Look directly at the committee members.

### What to Say
> *"To conclude:*
>
> *1. We have successfully addressed Delhi's **98.8% urban air monitoring void** by developing a spatio-temporal machine learning framework capable of daily 1 km resolution inference across all 3,116 cells.*
>
> *2. Through **5-Fold Station-Grouped Cross-Validation**, Random Forest proved superior to the standard IDW baseline, achieving a **+8.12% gain in Balanced Accuracy** and a **+18.38% gain in Severe event recall (78.50% vs 60.12%)**.*
>
> *3. Over **95.7% of all classification errors are strictly adjacent 1-category shifts**, confirming strong ordinal calibration.*
>
> *4. The entire codebase is fully reproducible, validated with **165 passing automated tests**, and packaged in an interactive research dashboard.*
>
> *Thank you very much. I am now ready to answer questions from the committee."*

---

## Demonstration Fallback & Emergency Procedures

| Failure Scenario | Immediate Action | Backup Explanation |
| :--- | :--- | :--- |
| **Streamlit Server Crashes** | In PowerShell: `python -m streamlit run app/streamlit_app.py --server.port 8501` | "The dashboard is reloading; in the interim, all outputs are verified in our static publication figures in `outputs/figures/`." |
| **Browser Freezes or Hangs** | Open fresh Chrome window to `http://localhost:8501/?page=overview` | Clear client-side DOM tab; the server daemon maintains state in memory. |
| **Basemap Fails to Render** | In Map Controls: Switch dropdown to "None (Minimalist Blank)" | "The model predictions and ground stations render independently on Cartesian coordinates; basemap tiles are an optional raster backdrop." |
| **Map Rendering Lag** | Reduce category filter (uncheck "Moderate" to display 600 instead of 3,116 points) | Demonstrates interactive filtering capabilities while restoring browser rendering speed. |
