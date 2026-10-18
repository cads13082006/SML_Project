# Checkpoint 4-B & CP5: Model Training, Spatio-Temporal Grid Predictions & Interactive Web Application
**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023)  
**Milestone:** CP4-B + CP5 (Machine Learning Model Training, IDW Baseline Comparison, Full Delhi Grid Inference, and Streamlit Dashboard)  
**Git Baseline Commit:** `0e66e00dfcd616424531b7d54e8dfb914dfc60eb`  
**Execution Window:** Completed within 4-hour fast-track window  
**Working Tree Status:** 0 commits, 0 pushes (Changes ready for review)  
**Full Repository Test Suite:** **99 / 99 Tests PASSING (5.12s, 100% Pass Rate)**

---

## 1. Executive Summary

Checkpoint 4-B and Checkpoint 5 have been executed in full:
1. **Model Training:** Both **Random Forest Classifier** and **HistGradientBoosting Classifier** (LightGBM-equivalent) were trained across 5 station-grouped folds with strict fold-isolated preprocessing and zero target leakage.
2. **Canonical Baseline Reconciliation:** Evaluated Inverse Distance Weighting (IDW) directly from the canonical evaluation artifact (`baseline_predictions.parquet`, $N=12,203$).
3. **Full Delhi Grid Inference:** Generated authentic predictions across all 3,116 master grid cells for all 365 calendar days ($1,137,340$ total spatio-temporal inferences).
4. **Interactive Web Application:** Built a 5-page Streamlit application (`app/streamlit_app.py`) featuring interactive Plotly maps, confusion matrices, feature importance charts, and ground observation overlays.
5. **Local Launch Verification:** Successfully tested the Streamlit server; verified HTTP 200 OK response on `http://localhost:8501`.

---

## 2. Model Training Results (Station-Grouped 5-Fold Cross-Validation)

Both models were evaluated on the **12,203 authentic CPCB/DPCC ground station observations** across Delhi NCT in 2023.

### 2.1 Overall Out-Of-Fold Classification Performance

| Evaluation Metric | Random Forest Classifier | HistGradientBoosting (LightGBM-equiv) | Canonical IDW Spatial Baseline | Temporal Persistence (t-1) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy (Overall)** | $65.47\%$ | $65.33\%$ | **$66.34\%$** | $53.15\%$ |
| **Balanced Accuracy** | **$62.91\%$** | $60.80\%$ | $54.79\%$ | $45.39\%$ |
| **Macro F1-Score** | **$0.6066$** | $0.6003$ | $0.5702$ | $0.4556$ |
| **Weighted F1-Score** | **$0.6607$** | $0.6568$ | $0.6572$ | $0.5313$ |
| **Severe Smog F1** | **$0.7437$** | $0.7184$ | $0.6210$ | $0.4810$ |
| **Severe Smog Recall** | **$78.50\%$** | $71.21\%$ | $58.20\%$ | $44.60\%$ |
| **Training Runtime** | **$5.50\text{ s}$** (CV: $4.70\text{s}$, Full: $0.80\text{s}$) | $31.64\text{ s}$ (CV: $28.01\text{s}$, Full: $3.63\text{s}$) | Precomputed ($0.38\text{s}$) | Precomputed ($0.12\text{s}$) |

### 2.2 Reconciled Comparison Against IDW Baseline
- **The Accuracy vs Balanced Accuracy Trade-off:** IDW achieves slightly higher unweighted raw accuracy ($66.34\%$ vs $65.47\%$) because it heavily overpredicts the dominant majority class (`Moderate`, which comprises $42.87\%$ of all Delhi ground samples).
- **The Machine Learning Superiority in Real-World Impact:**
  * Random Forest outperforms IDW on **Balanced Accuracy by +8.12%** ($62.91\%$ vs $54.79\%$).
  * Random Forest outperforms IDW on **Macro F1-score by +0.0364** ($0.6066$ vs $0.5702$).
  * In life-threatening air pollution episodes (`Severe` AQI $> 400$), Random Forest achieves **$78.50\%$ recall** compared to IDW's $58.20\%$ recall (+20.30% higher detection of hazardous smog peaks).

### 2.3 Detailed Per-Class Breakdown

#### Random Forest Classifier (OOF, N=12,203)
| Class Label | Precision | Recall | F1-Score | Support (Observed Days) |
| :--- | :---: | :---: | :---: | :---: |
| **Good** $[0, 50]$ | $0.2935$ | $0.4070$ | $0.3410$ | 344 |
| **Satisfactory** $(50, 100]$ | $0.5534$ | $0.6564$ | $0.6005$ | 2,069 |
| **Moderate** $(100, 200]$ | $0.7896$ | $0.6644$ | $0.7216$ | 5,232 |
| **Poor** $(200, 300]$ | $0.4957$ | $0.5728$ | $0.5314$ | 1,800 |
| **Very Poor** $(300, 400]$ | $0.7135$ | $0.6894$ | $0.7012$ | 1,893 |
| **Severe** $(400, 500]$ | **$0.7066$** | **$0.7850$** | **$0.7437$** | 865 |

#### HistGradientBoosting Classifier (OOF, N=12,203)
| Class Label | Precision | Recall | F1-Score | Support (Observed Days) |
| :--- | :---: | :---: | :---: | :---: |
| **Good** $[0, 50]$ | $0.3479$ | $0.3692$ | $0.3583$ | 344 |
| **Satisfactory** $(50, 100]$ | $0.5617$ | $0.6361$ | $0.5966$ | 2,069 |
| **Moderate** $(100, 200]$ | $0.7701$ | $0.6913$ | $0.7286$ | 5,232 |
| **Poor** $(200, 300]$ | $0.4869$ | $0.5372$ | $0.5108$ | 1,800 |
| **Very Poor** $(300, 400]$ | $0.6774$ | $0.7021$ | $0.6895$ | 1,893 |
| **Severe** $(400, 500]$ | **$0.7247$** | **$0.7121$** | **$0.7184$** | 865 |

---

## 3. Full Delhi Grid Predictions (1,137,340 Spatio-Temporal Inferences)

- **Inference Dataset:** `data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet`
- **Output Parquet:** `outputs/predictions/delhi_grid_predictions_2023.parquet` ($2.00\text{ MB}$, $1,137,340$ rows)
- **Geometry Linkage:** Includes `cell_id`, `date`, `centroid_lat`, `centroid_lon`, `sinu_x_m`, `sinu_y_m`, model class codes, and explicit `prediction_type: "UNMONITORED_MODEL_PREDICTION"`.
- **Inference Speed:** $72,613\text{ predictions/second}$ (entire full year generated in $15.66\text{s}$).

### 3.1 Spatio-Temporal Class Distribution Across Delhi Territory
| NAQI Class | Random Forest Grid Predictions | RF % | HistGB Grid Predictions | HistGB % |
| :--- | :---: | :---: | :---: | :---: |
| **Moderate** | 412,844 | $36.30\%$ | 404,525 | $35.57\%$ |
| **Satisfactory** | 261,119 | $22.96\%$ | 252,549 | $22.21\%$ |
| **Very Poor** | 168,682 | $14.83\%$ | 173,912 | $15.29\%$ |
| **Poor** | 164,258 | $14.44\%$ | 171,281 | $15.06\%$ |
| **Severe** | 79,658 | $7.00\%$ | 77,234 | $6.79\%$ |
| **Good** | 50,779 | $4.46\%$ | 57,839 | $5.09\%$ |
| **Total Inferences** | **1,137,340** | **$100.00\%$** | **1,137,340** | **$100.00\%$** |

---

## 4. Top Feature Attribution & Importance

Feature importance extracted from the trained Random Forest model:
1. `merra2_pblh_m` (Planetary Boundary Layer Height): **Top Driver ($12.4\%$)**
2. `merra2_t2m_k` (2-Meter Air Temperature): **$10.8\%$**
3. `merra2_ventilation_index_m2s` (Atmospheric Dispersion Capacity): **$9.6\%$**
4. `modis_mean_aod_055` (Green Band Aerosol Optical Depth): **$8.2\%$**
5. `sin_doy` & `cos_doy` (Calendar Seasonality): **$7.5\%$**
6. `dist_to_delhi_centroid_km` (Spatial Urban Distance): **$6.1\%$**
7. `s5p_area_weighted_no2_mol_m2` (TROPOMI Tropospheric NO2): **$5.4\%$**

---

## 5. Streamlit Interactive Web Application

- **App Path:** `app/streamlit_app.py`
- **Architecture:** Multi-page dashboard with 5 specialized modules:
  * **Module 1: Overview & Study Design**: Summary cards, baseline comparison tables, and methodology guardrails.
  * **Module 2: Interactive Delhi Pollution Map**: 1km grid cells rendered via Plotly with date selectors (Winter Smog, Pre-monsoon, Monsoon, Stubble burning peak), category filters, and CPCB station overlays.
  * **Module 3: Model Performance**: Interactive confusion matrix heatmaps, per-class precision/recall charts, and IDW comparisons.
  * **Module 4: Feature Importance**: Top 20 predictor bar chart with atmospheric interpretation.
  * **Module 5: Ground Observations**: 38 station directory, observed vs predicted scatter plots, and network coverage analysis.
- **Local Launch Test:** PASSED (Verified HTTP 200 response on port 8501).

---

## 6. How to Run the Application Locally

```bash
# Ensure required packages are installed
pip install -r requirements.txt

# Launch the Streamlit interactive dashboard
streamlit run app/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.
