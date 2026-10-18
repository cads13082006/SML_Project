# Checkpoint 4-A (CP4-A): ML Readiness, Model Protocol & Execution Preparation Report
**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023)  
**Milestone:** CP4-A (Machine Learning Readiness Audit & Model Training Protocol)  
**Git Baseline Commit:** `0e66e00dfcd616424531b7d54e8dfb914dfc60eb`  
**Working Tree Status:** Clean (0 uncommitted tracked changes, 0 pushes)  
**Status:** **COMPLETE & SEALED (10/10 Readiness Checks PASS, 99/99 Full Repository Tests PASS)**

---

## 1. Executive Summary

Checkpoint 4-A initiates **Checkpoint 4 (CP4: Machine Learning Model Development)**. Following the approved fast-track strategy, all frozen inputs from CP3-G and evaluation protocols from CP3-F were audited and verified bit-for-bit without restarting earlier phases or altering frozen data.

The ML training protocol has been formalized to benchmark **Random Forest Classifier** and **HistGradientBoosting Classifier** (scikit-learn's native, high-performance gradient boosting tree architecture supporting native NaNs, serving as an exact architectural equivalent to LightGBM) against existing empirical baselines (**Inverse Distance Weighting IDW**, **Temporal Persistence**, and **Climatology**).

All 10 CP4-A readiness checks passed in 1.15 seconds, and all 99 repository unit tests passed in 5.22 seconds with zero failures.

---

## 2. Frozen Input Audit & Cryptographic Integrity

Every frozen artifact from Checkpoint 3-G was independently audited against the cryptographic manifest at `data/processed/train_ready/dataset_hashes.sha256`:

| Artifact Path | Expected / Actual SHA-256 (First 16 chars) | Records / Shape | Cryptographic Status |
| :--- | :--- | :---: | :---: |
| `data/processed/train_ready/delhi_staml_training_dataset.parquet` | `fef9acdaea2fb340` | 12,203 rows $\times$ 59 cols | **MATCH (PASS)** |
| `data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet` | `651c08c849d6661f` | 1,137,340 rows $\times$ 50 cols | **MATCH (PASS)** |
| `data/processed/train_ready/feature_metadata.json` | `22ab97277f781020` | 46 Allowlisted features | **MATCH (PASS)** |
| `data/processed/train_ready/schema_manifest.json` | `76d4439c20c9d0cf` | 59 train / 50 inf cols | **MATCH (PASS)** |
| `data/processed/train_ready/fold_imputation_scalers.json` | `8b0ac6f904ca6fa1` | 5 CV folds isolated | **MATCH (PASS)** |
| `data/processed/evaluation/spatial_cv_splits.parquet` | `bbb22c6dd587430e` | 12,203 rows $\times$ 13 cols | **MATCH (PASS)** |
| `data/processed/evaluation/station_grouped_splits.parquet` | `792ae273da937170` | 12,203 rows $\times$ 22 cols | **MATCH (PASS)** |
| `data/processed/evaluation/spatial_block_splits.parquet` | `66ec468648e5162e` | 12,203 rows $\times$ 21 cols | **MATCH (PASS)** |
| `data/processed/evaluation/buffered_holdout_splits.parquet` | `b74da7fff19dc4fe` | 122,030 rows $\times$ 6 cols | **MATCH (PASS)** |
| `data/processed/evaluation/temporal_holdout_splits.parquet` | `b6419b0afe0a4ff8` | 12,203 rows $\times$ 22 cols | **MATCH (PASS)** |
| `data/processed/master_panel/master_analytical_panel_2023.parquet` | `835aae3fe9229e10` | 1,137,340 rows $\times$ 64 cols | **MATCH (PASS)** |

**Cardinal Invariants:**
- Training primary key `(station_id, date)` duplicates: **0**
- Full-grid inference primary key `(cell_id, date)` duplicates: **0**
- Monitored stations: **38** authentic CPCB/DPCC monitoring stations
- Calendar dates: **365** days (January 1, 2023 to December 31, 2023)
- Master grid cells: **3,116** cells ($1\text{ km} \times 1\text{ km}$ MODIS Sinusoidal projection)

---

## 3. Authentic Ground Target Class Distribution

The classification target is `target_aqi_overpass_category`, reflecting authentic CPCB/DPCC ground measurements collocated during satellite overpass hours ($10:30\text{--}14:30\text{ IST}$).

### 3.1 Class Counts & Frequencies (12,203 Total Samples)

| NAQI Category | Integer Code | CPCB NAQI Range | Observed Min–Max | Sample Count | Class % | Imbalance Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Good** | `0` | $[0, 50]$ | $5.00 - 50.00$ | 344 | $2.82\%$ | $1 : 15.2$ |
| **Satisfactory** | `1` | $(50, 100]$ | $50.33 - 100.00$ | 2,069 | $16.95\%$ | $1 : 2.5$ |
| **Moderate** | `2` | $(100, 200]$ | $100.33 - 200.00$ | 5,232 | $42.87\%$ | $1 : 1.0$ (Majority) |
| **Poor** | `3` | $(200, 300]$ | $200.33 - 300.00$ | 1,800 | $14.75\%$ | $1 : 2.9$ |
| **Very Poor** | `4` | $(300, 400]$ | $300.33 - 400.00$ | 1,893 | $15.51\%$ | $1 : 2.8$ |
| **Severe** | `5` | $(400, 500]$ | $400.33 - 500.00$ | 865 | $7.09\%$ | $1 : 6.0$ |
| **Total** | — | $[0, 500]$ | **$5.00 - 500.00$** | **12,203** | **$100.00\%$** | — |

- **Target Null Count:** **0** ($100\%$ authentic, complete observations).
- **Continuous AQI Statistics:** Mean $= 197.44$, Median $= 160.00$, Std $= 114.56$, IQR $= [113.67, 269.00]$.
- **Class Imbalance Handling:** Addressed via cost-sensitive learning (`class_weight='balanced'`) fitted strictly on training folds. Synthetic resampling (SMOTE) is strictly prohibited before splitting.

---

## 4. Canonical Feature Set ($X$) & Schema Parity

The canonical feature space $X$ contains exactly **46 predictor features** allowlisted in `feature_metadata.json`:

```
Predictor Feature Groups (Total 46):
├── Spatial & Geometric (6)      : sinu_x_m, sinu_y_m, centroid_lat, centroid_lon, dist_to_delhi_centroid_km, nct_overlap_fraction
├── Temporal & Calendar (10)     : sin_doy, cos_doy, sin_month, cos_month, sin_dow, cos_dow, is_weekend, season_Winter, season_Pre_Monsoon, season_Monsoon
├── Reanalysis Meteorology (15)  : merra2_t2m_k, merra2_pblh_m, merra2_u10m_mps, merra2_v10m_mps, merra2_wind_speed_mps, merra2_wind_speed_cubed,
│                                  merra2_wind_direction_from_deg, merra2_wind_dir_sin, merra2_wind_dir_cos, merra2_rh_pct, merra2_surface_pressure_pa,
│                                  merra2_surface_pressure_kpa, merra2_inv_pblh, merra2_inv_wind_speed, merra2_ventilation_index_m2s
├── Satellite Aerosol (5)        : modis_mean_aod_047, modis_mean_aod_055, modis_angstrom_exponent_470_550, modis_valid_coverage_fraction, modis_valid_passes_count
├── Satellite Trace Gas (4)      : s5p_area_weighted_no2_mol_m2, s5p_mean_qa, s5p_valid_footprints_count, s5p_effective_coverage_fraction
└── Sensor QA Indicators (6)     : is_observed_modis, modis_missing_cloud_screened, modis_missing_no_swath, is_observed_s5p, s5p_missing_cloud_screened, s5p_missing_orbital_gap
```

### 4.1 Strict Target Isolation & Leakage Audit
- Ground targets (`target_aqi_overpass`, `target_aqi_overpass_category`): **Excluded from $X$ (0 leaks)**.
- Station metadata (`station_id`, `station_name`, `station_latitude`, `station_longitude`): **Excluded from $X$ (0 leaks)**.
- Spatial interpolation features (`pred_idw`, etc.): **Excluded from $X$ (0 leaks)**.
- Schema Parity: Order, naming, and data types (35 `float32`, 11 `int8`) match bit-for-bit between training ($12,203 \times 59$) and inference ($1,137,340 \times 50$).

### 4.2 Physical Missingness Profile
All spatial, temporal, calendar, distance, meteorological, and sensor quality indicator features have **0.00% missingness**. Missing values are confined strictly to physical/telemetry constraints:
- `modis_mean_aod_047`, `modis_mean_aod_055`, `modis_angstrom_exponent_470_550`: $41.38\%$ ($5,050$ samples, cloudy/no-retrieval days).
- `s5p_area_weighted_no2_mol_m2`, `s5p_mean_qa`: $26.81\%$ ($3,272$ samples, cloud-screened $\text{QA} < 0.75$ or orbital swath gap).
- `merra2_wind_direction_from_deg`, `merra2_wind_dir_sin`, `merra2_wind_dir_cos`: $0.09\%$ ($11$ samples, physically undefined calm wind conditions $W < 0.1\text{ m/s}$).

---

## 5. Machine Learning Software Environment & Available Models

System environment check confirmed:
- **Python:** `3.14.0` (64-bit on Windows)
- **Core ML Packages:**
  * `scikit-learn`: **v1.9.0** (Installed and active)
  * `scipy`: **v1.16.2** (Installed and active)
  * `numpy`: **v2.3.4** (Installed and active)
  * `pandas`: **v2.3.3** (Installed and active)
  * `pyarrow`: **v21.0.0** (Installed and active)
- **External Tree Libraries:** `xgboost`, `lightgbm`, `torch` are not installed.
- **Fast-Track Solution:** Per user instructions (*"Do not waste time installing unnecessary packages. If XGBoost/LightGBM are unavailable, continue with Random Forest and a compatible existing alternative"*):
  1. **Random Forest Classifier (`RandomForestClassifier`):** Configured with fold-isolated median imputation inside the pipeline.
  2. **HistGradientBoosting Classifier (`HistGradientBoostingClassifier`):** Built-in scikit-learn ensemble inspired by LightGBM. It natively evaluates histogram binning, directly handles `NaN` values without artificial imputation, supports sample/class weighting, and runs with fast C-level execution.

---

## 6. CP4 Model Training & Cross-Validation Protocol

### 6.1 Primary Protocol: 5-Fold Station-Grouped Cross-Validation
- **Strategy:** Out-Of-Fold (OOF) cross-validation where all observations from a physical monitoring station are held out together ($k \in \{0, 1, 2, 3, 4\}$).
- **Collocation Lock:** Collocated monitoring pairs are mathematically locked into the same fold to prevent spatial collocation leakage:
  * Pusa monitors (`CPCB_DEL_030` DPCC, `CPCB_DEL_031` IMD): **Locked in Fold 4** ($1,095$ joint observations).
  * Lodhi Road monitors (`CPCB_DEL_017` IITM, `CPCB_DEL_018` IMD): **Locked in Fold 2** ($730$ joint observations).
- **Fold Distribution:**
  * Fold 0: 8 stations, 2,509 observations
  * Fold 1: 7 stations, 2,357 observations
  * Fold 2: 8 stations, 2,444 observations
  * Fold 3: 7 stations, 2,334 observations
  * Fold 4: 8 stations, 2,559 observations
  * **Total:** 38 stations, 12,203 observations

### 6.2 Fold-Isolated Preprocessing & Leakage Firewall
```
                       ┌────────────────────────────────────────┐
                       │  Station-Grouped Fold k Held Out       │
                       └───────────────────┬────────────────────┘
                                           │
                 ┌─────────────────────────┴─────────────────────────┐
                 │                                                   │
                 ▼                                                   ▼
     Training Fold (cv != k)                             Testing Fold (cv == k)
  ┌─────────────────────────────┐                     ┌─────────────────────────────┐
  │ Fit Imputer (Medians)       │                     │ Transform using Train       │
  │ Fit Class Weights           │ ── Parameters ───>  │ Medians (or native NaNs)    │
  │ Fit Model (RF / HistGB)     │                     │ Out-Of-Fold Prediction      │
  └─────────────────────────────┘                     └─────────────────────────────┘
```

### 6.3 Baseline Benchmarks to Beat (From CP3-F)
Models must outperform established non-ML baselines evaluated on identical folds:

| Benchmark Model | Methodology | Accuracy | Macro-F1 | MAE (AQI) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **IDW Spatial Interpolation** | Inverse Distance Weighting ($p=2.0$) | **$61.74\%$** | **$0.5702$** | $33.63$ | $0.8188$ |
| **Temporal Persistence** | $t-1$ day ground AQI carried forward | $50.57\%$ | $0.4705$ | $53.54$ | $0.5406$ |
| **Global Climatology** | Historical ground mean/mode | $42.87\%$ | $0.2372$ | $82.52$ | $0.0000$ |

---

## 7. Deliverables & Pipeline Files Created

1. **Model Protocol Specification:** [src/models/model_protocol.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/model_protocol.py)
   - Canonical dataclasses, constants, class mappings, `PipelineFactory`, fold-isolated pipelines, and multiclass metrics.
2. **Station-Grouped Training Pipeline:** [src/models/train_station_grouped_models.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/models/train_station_grouped_models.py)
   - Automated 5-fold training and out-of-fold prediction generator for Random Forest and HistGradientBoosting.
3. **Machine-Readable Model Config:** [configs/cp4_model_config.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/configs/cp4_model_config.json)
   - Configuration schema, reproducibility random seeds (`SEED=42`), dataset hashes, hyperparameters, and baseline metrics.
4. **Validation Suite:** [src/validation/validate_cp4a_readiness.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/src/validation/validate_cp4a_readiness.py)
   - 10-point audit verifying Git HEAD, SHA-256 hashes, schemas, class distributions, and pipeline instantiation.
   - Outputs: [outputs/metrics/cp4a_readiness_audit_report.json](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/outputs/metrics/cp4a_readiness_audit_report.json).
5. **Unit Test Suite:** [tests/test_cp4a_model_protocol.py](file:///d:/DBMS%20PROJECT%20air%20pollution/UrbanAirQualityPatternClassifier/tests/test_cp4a_model_protocol.py)
   - 11 comprehensive automated tests covering isolation, collocation, NAQI breakpoints, and metrics.

---

## 8. Verification & Test Suite Execution

### 8.1 CP4-A Readiness Audit (10/10 PASS in 1.15s)
- `check_01_git_baseline`: **PASS** (HEAD `0e66e00dfcd616424531b7d54e8dfb914dfc60eb`, clean working tree).
- `check_02_sha256_hashes`: **PASS** (11 frozen files verified bit-for-bit).
- `check_03_cardinality`: **PASS** (12,203 train rows, 1,137,340 inference rows, 0 duplicate keys).
- `check_04_target_integrity`: **PASS** (6 NAQI classes, 0 nulls, exact breakpoint adherence).
- `check_05_feature_isolation_and_parity`: **PASS** (46 canonical features, 0 target leaks, matching dtypes).
- `check_06_station_folds_and_collocation`: **PASS** (38 stations, Pusa in Fold 4, Lodhi Road in Fold 2).
- `check_07_physical_missingness`: **PASS** (0 unphysical nulls, nulls bounded to satellite/calm-wind telemetry).
- `check_08_pipeline_factory`: **PASS** (RF & HistGB pipelines fit, predict, probabilities sum to 1.0).
- `check_09_model_configuration`: **PASS** (`cp4_model_config.json` verified with seed 42).
- `check_10_evaluation_splits_reusability`: **PASS** (All 4 evaluation split files present and readable).

### 8.2 Unit Test Execution
- **CP4-A Dedicated Unit Tests:** **11 / 11 PASSED** in 0.24s.
- **Full Repository Test Suite:** **99 / 99 PASSED** in 5.22s (100% pass rate).

---

## 9. Blockers & Risks

- **Blockers:** **NONE**. All datasets, split files, models, and evaluation scripts are ready for execution.
- **No Unnecessary Installs:** Scikit-learn 1.9.0 is already present and fully configured with `RandomForestClassifier` and `HistGradientBoostingClassifier`.

---

## 10. Next Milestone: Checkpoint 4-B (CP4-B Model Training)

The training pipeline is fully configured and ready for immediate execution in **Checkpoint 4-B**.

**Execution Command for CP4-B:**
```bash
python src/models/train_station_grouped_models.py --model all --seed 42
```
This will train both Random Forest and HistGradientBoosting classifiers across the 5 station-grouped folds, generate out-of-fold predictions on all 12,203 ground observations, compute confusion matrices and per-class metrics, and benchmark performance directly against IDW and Persistence.
