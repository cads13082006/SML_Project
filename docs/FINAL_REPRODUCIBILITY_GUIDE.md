# Comprehensive Final Reproducibility Guide

**Project:** UrbanAirQualityPatternClassifier  
**Scope:** Delhi NCT 2023 Spatio-Temporal Air Quality Pattern Classification  
**Baseline Git Commit:** `0e66e00dfcd616424531b7d54e8dfb914dfc60eb`  
**Working Tree Status:** Clean tracked tree (0 commits, 0 pushes)  
**Python Version:** Python 3.14 (compatible with Python 3.10+)

---

## 1. Quickstart & Verification in 60 Seconds

To verify the complete computational and scientific integrity of this project from scratch:

```bash
# 1. Activate your virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# 2. Run the complete repository automated test suite (149+ unit tests)
python -m unittest discover tests

# 3. Check git tree status (ensure 0 commits, 0 pushes)
git status
```

Expected output:
```
Ran 149 tests in ~10s
OK
```

---

## 2. Directory Structure & Key Deliverables

```
UrbanAirQualityPatternClassifier/
├── configs/                          # Experiment and protocol configurations
├── data/
│   ├── processed/
│   │   ├── evaluation/               # Spatial, station-grouped, and buffered split manifests
│   │   ├── ground_targets/           # 38 ground stations metadata & target series
│   │   ├── master_grid_geometry.geojson  # 3,116 official 1 km sinusoidal grid cells
│   │   └── train_ready/              # Frozen training matrix & full-grid inference feature parquet
│   └── raw/
│       └── delhi_boundary/           # Official Delhi NCT administrative boundary GeoJSON
├── docs/
│   ├── CP3G_DATASET_FREEZE_REPORT.md
│   ├── CP4D_FINAL_STATISTICAL_AUDIT.md
│   ├── CP4E_ERROR_ANALYSIS_REPORT.md
│   ├── CP5A_GRID_INFERENCE_AUDIT.md
│   ├── FINAL_SCIENTIFIC_REPORT.md    # 23-section comprehensive scientific report
│   └── FINAL_REPRODUCIBILITY_GUIDE.md # This guide
├── outputs/
│   ├── figures/
│   │   ├── cp5a_grid_inference/      # 4 CP5-A figures
│   │   └── cp5b_final_maps/          # 10 publication-quality final maps
│   ├── metrics/                      # Audit JSONs, bootstrap CIs, and metrics CSVs
│   ├── models/                       # rf_full_model.joblib, hgb_full_model.joblib, OOF parquets
│   ├── predictions/                  # delhi_grid_predictions_2023.parquet (1,137,340 rows)
│   └── tables/                       # 10 manuscript-ready CSV tables & figure inventory
├── src/
│   ├── analysis/                     # Audit & synthesis scripts (CP4-D, CP4-E, CP5-A, CP5-B)
│   └── models/                       # Training, spatial evaluation, and full-grid prediction
└── tests/                            # 12 test modules covering all checkpoints
```

---

## 3. Step-by-Step Reproduction Pipeline

### Step 3.1: Environment Setup
Ensure dependencies from `requirements.txt` are installed:
```bash
pip install -r requirements.txt
```

### Step 3.2: Verify Pre-ML Frozen Datasets (CP3-G)
Verify the 12,203 ground training samples, 1,137,340 grid-days, 46 canonical features, and absence of target leakage:
```bash
python tests/test_cp3g_dataset_freeze.py
```

### Step 3.3: Inspect Station-Grouped Model Training (Protocol A)
Inspect the trained Random Forest and HistGradientBoosting out-of-fold evaluations:
```bash
python tests/test_cp4b_model_training.py
```

### Step 3.4: Inspect Spatial-Block & Buffered Evaluations (Protocol B & C)
Verify the 5-block spatial cross-validation and 5 km / 10 km buffer exclusions:
```bash
python tests/test_cp4c_spatial_evaluation.py
```

### Step 3.5: Re-Run Statistical Bootstrap Comparison (CP4-D)
Execute the 1,000-iteration station-cluster bootstrap and hypothesis testing audit:
```bash
python src/analysis/run_cp4d_final_audit.py
python tests/test_cp4d_statistical_comparison.py
```

### Step 3.6: Re-Run Comprehensive Error Analysis (CP4-E)
Audit classwise confusion matrices, Severe false negatives, and meteorological inversion regimes:
```bash
python src/analysis/run_cp4e_error_analysis.py
python tests/test_cp4e_error_analysis.py
```

### Step 3.7: Re-Run Full-Grid Inference Audit (CP5-A)
Audit the 1,137,340 grid-day prediction artifact, 0 duplicates, 0 nulls, and probability normalization:
```bash
python src/analysis/run_cp5a_grid_inference_audit.py
python tests/test_cp5a_grid_inference.py
```

### Step 3.8: Re-Generate Final Manuscript Tables & Publication Maps (CP5-B)
Synthesize all 10 manuscript-ready CSV tables and 10 publication maps:
```bash
python src/analysis/run_cp5b_final_synthesis.py
```

---

## 4. Manuscript Table Inventory

All manuscript tables are saved in `outputs/tables/`:

| Table | File Name | Description | Key Metric / Count |
| :--- | :--- | :--- | :---: |
| **Table 1** | `table1_dataset_inventory.csv` | Full inventory of ground, satellite, reanalysis, and grid datasets | 6 primary sources |
| **Table 2** | `table2_class_support_distribution.csv` | Ground training support vs Full-Grid RF and HGB class predictions | 12,203 vs 1,137,340 rows |
| **Table 3** | `table3_station_grouped_evaluation.csv` | Protocol A (5-Fold Station-Grouped CV) performance comparison | RF BalAcc: 62.91% vs IDW: 54.79% |
| **Table 4** | `table4_spatial_and_buffered_evaluation.csv` | Protocol B & C: Block-Macro and Pooled Spatial/Buffer Metrics | RF Block BalAcc: 60.45% vs IDW: 53.68% |
| **Table 5** | `table5_statistical_comparisons.csv` | Station-Cluster Bootstrap ($B=1000$) 95% CIs and $p$-values | RF vs IDW BalAcc Diff: +8.17%, $p < 0.001$ |
| **Table 6** | `table6_classwise_error_metrics.csv` | Precision, recall, F1, adjacent error %, and distant error % | Severe Recall: 78.50%, Adj Error: 93.9% |
| **Table 7** | `table7_seasonal_error_metrics.csv` | Seasonal breakdown: Monsoon, Pre-Monsoon, Winter, Post-Monsoon | Post-Monsoon Severe Recall: 79.90% |
| **Table 8** | `table8_feature_importance.csv` | Top 15 permutation feature rankings, Gini index, and physical role | Top predictor: `merra2_pblh_daily_mean` |
| **Table 9** | `table9_full_grid_predicted_distribution.csv` | Monthly predicted NAQI category composition across 2023 | Nov Severe: 44.8%, July Severe: 0.0% |
| **Table 10** | `table10_model_disagreement_and_confidence.csv` | Prediction confidence across 4 seasonal benchmark dates | Nov 5 Mean Confidence: 0.9185 |
| **Inventory** | `figure_inventory.csv` | Metadata, captions, and source artifacts for all 10 publication maps | 10 maps documented |

---

## 5. Final Publication Map Inventory

All publication maps are saved at 300 DPI in `outputs/figures/cp5b_final_maps/`:

1. `01_annual_rf_predicted_aqi_category_distribution.png`: Modal predicted category across 2023 (Random Forest).
2. `02_annual_hgb_predicted_aqi_category_distribution.png`: Modal predicted category across 2023 (HistGradientBoosting).
3. `03_representative_winter_spatial_prediction.png`: Dense winter smog episode (2023-01-15, Moderate to Very Poor).
4. `04_representative_pre_monsoon_spatial_prediction.png`: Pre-monsoon dust event (2023-04-15, Moderate to Poor).
5. `05_representative_monsoon_spatial_prediction.png`: Monsoon clean washout (2023-07-15, Widespread Satisfactory).
6. `06_representative_post_monsoon_spatial_prediction.png`: Stubble burning peak (2023-11-05, Severe across entire domain).
7. `07_rf_hgb_spatial_disagreement.png`: Annual spatial disagreement rate between RF and HGB (Domain mean: 15.42%).
8. `08_prediction_confidence_distribution.png`: Dual-panel confidence comparison: Winter boundary transitions vs Stubble peak.
9. `09_station_distribution_and_coverage.png`: 38 CAAQMS stations with land use classification, 5 km buffers, and grid overlay.
10. `10_spatial_block_and_buffer_geometry.png`: 5 geographic evaluation blocks with 10 km spatial buffer exclusion rings.

---

## 6. Strict Scientific Limitations & Guardrails

When reporting or citing results from this study:
1. **Terminology Standard:** Always describe full-grid predictions as **“Delhi grid-level AQI category predictions for 2023”**. Unmonitored grid cells are model predictions, not direct ground measurements.
2. **Collocated Accuracy:** Never report the 86.69% collocated diagnostic agreement as independent validation. True generalization must be cited from Protocol A (62.91% balanced accuracy) or Protocol B (59.98% balanced accuracy).
3. **Probability Confidence:** Random Forest maximum voting probability is not calibrated Bayesian uncertainty.
4. **Causality:** Feature importance rankings reflect predictive utility in the ensemble, not verified causal mechanisms.
5. **Data Integrity:** Zero synthetic data was used; zero ground targets were modified.
