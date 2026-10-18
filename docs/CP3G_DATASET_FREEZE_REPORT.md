# Checkpoint 3-G (CP3-G) Final Execution & Dataset Freeze Report
## Corrected Feature Engineering, Pre-ML Dataset Freeze, & Governance Integrity
**Project:** UrbanAirQualityPatternClassifier (Delhi NCT Air Pollution STAML Pipeline)  
**Date:** November 16, 2026  
**Git Baseline Commit:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (`main`, clean tracked tree)  
**Milestone Scope:** CP3-G ONLY (Feature Engineering, Dataset Freeze, and Validation). CP4 (model training) held strictly.

---

## 1. Executive Summary

Checkpoint 3-G (CP3-G) establishes the **canonical predictor feature pipeline**, enforces **strict $X/y$ target isolation**, materializes **frozen training and full-grid inference datasets**, and applies **cryptographic SHA-256 data governance** prior to machine learning model development in Checkpoint 4.

All 5 mandatory scientific corrections required during blueprint review have been implemented, audited, and verified against physical bounds and mathematical invariants.

### Key Deliverables & Summary Table
| Component / Deliverable | Specification | Realized Outcome | Status |
| :--- | :--- | :--- | :---: |
| **Canonical Feature Set ($X$)** | Strictly allowlisted environmental predictors | **Exactly 46 features** (35 float32, 11 int8) | **PASS** |
| **Training Dataset** | Station-day observations with targets & folds | **12,203 rows $\times$ 59 columns** (1.01 MB Parquet) | **PASS** |
| **Full-Grid Inference Dataset** | Domain-wide grid-days for spatial inference | **1,137,340 rows $\times$ 50 columns** (54.24 MB Parquet) | **PASS** |
| **Feature Schema Parity** | Predictor features in training vs inference | **46 / 46 features exactly identical** in name, order, and dtype | **PASS** |
| **Target Preservation** | Continuous AQI and 6 NAQI categories | **Max diff vs CP3-F.1 = $0.000000$**; zero missing targets | **PASS** |
| **Fold Preservation** | Protocol A 5-fold assignments & collocations | **100% identical to CP3-F**; Pusa and Lodhi Road locked | **PASS** |
| **Missingness Policy** | Explicit QA indicators; zero silent imputation | **Native NaNs preserved**; QA indicators derived from sensor source | **PASS** |
| **Fold-Isolated Scalers** | Imputation/scaling metadata for dense models | Persisted in `fold_imputation_scalers.json` (5 folds isolated) | **PASS** |
| **Cryptographic Governance** | SHA-256 manifest of datasets, schemas, splits | Hashed and persisted in `dataset_hashes.sha256` | **PASS** |
| **Automated Validation** | 13-point CP3-G dataset freeze validation suite | **13 / 13 checks PASSED** ($100\%$) | **PASS** |
| **Unit Test Suite** | Full repository test suite | **88 / 88 tests PASSING** ($100\%$) | **PASS** |
| **Git Baseline & Integrity** | Commit `68f74df8cdedd455576712d3c3b8af3ea7772b4f` | Clean tracked tree; **0 commits, 0 pushes** | **PRESERVED** |

---

## 2. Five Mandatory Scientific Corrections Verification

### Correction 1: Meteorological Wind-From Direction Convention
- **Scientific Rationale:** In meteorology, wind direction is defined as the direction from which the wind blows. Computing $\text{atan2}(U, V)$ gives the direction wind blows *towards*, producing an erroneous $180^\circ$ reversal. Furthermore, assigning an arbitrary $0^\circ$ to calm conditions falsely indicates northerly wind.
- **Mathematical Implementation:**
  $$\theta_{\text{from}} = \text{degrees}(\text{atan2}(-U_{10}, -V_{10})) \pmod{360}$$
  $$\text{Calm condition } (W < 0.1\text{ m/s}) \implies \theta_{\text{from}} = \text{NaN}$$
- **Verification on Cardinal Directions:**
  - $U = +1, V = 0$ (Eastward flow, blowing from West) $\implies \theta_{\text{from}} = 270.0^\circ$ (Verified).
  - $U = 0, V = +1$ (Northward flow, blowing from South) $\implies \theta_{\text{from}} = 180.0^\circ$ (Verified).
  - $U = -1, V = 0$ (Westward flow, blowing from East) $\implies \theta_{\text{from}} = 90.0^\circ$ (Verified).
  - $U = 0, V = -1$ (Southward flow, blowing from North) $\implies \theta_{\text{from}} = 0.0^\circ$ (Verified).
  - $U = 0, V = 0$ (Calm, $W=0.0\text{ m/s}$) $\implies \theta_{\text{from}} = \text{NaN}$, $\sin(\theta) = \text{NaN}$, $\cos(\theta) = \text{NaN}$ (Verified).

### Correction 2: Ventilation Index Physical Bounds
- **Scientific Rationale:** Ventilation Index ($\text{VI} = \text{PBLH} \times W$) represents atmospheric volume available for pollutant dispersion per unit time. It must be interpreted as a physical dispersion capacity proxy, not a direct AQI estimate.
- **Mathematical Implementation:**
  $$\text{VI} = \text{PBLH}_{\text{overpass}} \times W_{\text{overpass}} \quad [\text{m}^2/\text{s}]$$
  $$\text{Invalid / missing input } \implies \text{VI} = \text{NaN}$$
- **Observed Distribution in Training Dataset:**
  - Minimum VI: $32.41\text{ m}^2/\text{s}$ (severe winter stagnation).
  - Median VI: $6,098.37\text{ m}^2/\text{s}$ (typical urban convective mixing).
  - Maximum VI: $44,797.10\text{ m}^2/\text{s}$ (pre-monsoon high-wind convective afternoon).
  - Physical admissibility: $100\%$ positive, zero unphysical values.

### Correction 3: Angstrom Exponent Proxy & Positive AOD Enforcement
- **Scientific Rationale:** Angstrom exponent describes aerosol optical spectral dependence and is a qualitative proxy for particle-size distribution. It does not independently establish aerosol chemical composition or combustion origin. Taking logs of zero or negative optical depths or substituting arbitrary epsilons distorts the spectral slope.
- **Mathematical Implementation:**
  $$\alpha_{470-550} = -\frac{\ln(\text{AOD}_{470} / \text{AOD}_{550})}{\ln(470 / 550)}$$
  $$\text{Condition: } \text{AOD}_{470} > 0 \quad \text{and} \quad \text{AOD}_{550} > 0 \quad \text{and} \quad \text{finite}$$
  $$\text{Otherwise } \implies \alpha_{470-550} = \text{NaN} \quad (\text{zero epsilon substitution})$$
- **Hand Calculation Verification:**
  - For $\text{AOD}_{470} = 1.0, \text{AOD}_{550} = 0.8$: $\alpha = -\ln(1.25) / \ln(0.854545) \approx \mathbf{1.42125}$ (Verified).
  - Observed Angström exponent range is 0.67–2.58 (observed median: $1.6421$). These values indicate variability in aerosol optical spectral dependence and may provide qualitative information about particle-size distribution. They do not independently establish aerosol chemical composition or combustion origin.

### Correction 4: Spatiotemporal Features & Metric Coordinates
- **Scientific Rationale:** Coordinates must remain in authentic projected meters without unprojected degree distortion. Station coordinates and grid centroid coordinates must be strictly segregated.
- **Implementation:**
  - Original CRS: MODIS Sinusoidal Tile h24v06 (Units: Meters).
  - Distance to official Delhi NCT centroid ($X_c = 7,525,453.45\text{ m}, Y_c = 3,185,015.23\text{ m}$) evaluated in kilometers:
    $$\text{dist\_to\_delhi\_centroid\_km} = \frac{1}{1000} \sqrt{(X_{\text{cell}} - X_c)^2 + (Y_{\text{cell}} - Y_c)^2}$$
  - Station coordinates (`station_sin_x_m`, `station_sin_y_m`) remain strictly inside training metadata; predictor features use grid coordinates (`sinu_x_m`, `sinu_y_m`).

### Correction 5: Explicit QA-Derived Missingness Indicators
- **Scientific Rationale:** Binary missingness flags must be derived from actual sensor retrieval flags, not arbitrary NaN detection.
- **Implementation:**
  - `is_observed_modis` $= 1$ iff $\text{modis\_missingness\_reason} == \text{'OBSERVED'}$.
  - `modis_missing_cloud_screened` $= 1$ iff cloud contamination flagged.
  - `modis_missing_no_swath` $= 1$ iff orbital swath boundary miss flagged.
  - `is_observed_s5p` $= 1$ iff $\text{s5p\_missingness\_reason} == \text{'OBSERVED'}$ (and $\text{QA} \ge 0.75$).
  - `s5p_missing_cloud_screened` $= 1$ iff cloud contamination flagged.
  - `s5p_missing_orbital_gap` $= 1$ iff orbital swath miss flagged.

---

## 3. Training vs Full-Grid Inference Schema Parity

```
+---------------------------------------------------------------------------------------------------+
| TRAINING DATASET (12,203 rows x 59 columns)                                                       |
|                                                                                                   |
| [11 Metadata Columns]                                                                             |
| station_id, station_name, station_latitude, station_longitude, station_sin_x_m, station_sin_y_m,  |
| associated_cell_id, date, day_of_year, station_cv_fold, geographic_block                          |
|                                                                                                   |
| [2 Target Columns]                                                                                |
| target_aqi_overpass, target_aqi_overpass_category                                                 |
|                                                                                                   |
| [46 Canonical Predictor Features X]                                                               |
| EXACT SAME 46 FEATURES AS INFERENCE (Same order, same units, same dtypes)                         |
+---------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+---------------------------------------------------------------------------------------------------+
| FULL-GRID INFERENCE DATASET (1,137,340 rows x 50 columns)                                         |
|                                                                                                   |
| [4 Metadata Columns]                                                                              |
| cell_id, date, day_of_year, is_inside_nct_polygon                                                 |
|                                                                                                   |
| [0 Target Columns]                                                                                |
| (Zero ground targets, zero station metadata, zero fold assignments)                               |
|                                                                                                   |
| [46 Canonical Predictor Features X]                                                               |
| EXACT SAME 46 FEATURES AS TRAINING (Same order, same units, same dtypes)                          |
+---------------------------------------------------------------------------------------------------+
```

### Complete 46-Feature Schema Inventory
1. `sinu_x_m` (float32, meters)
2. `sinu_y_m` (float32, meters)
3. `centroid_lat` (float32, degrees)
4. `centroid_lon` (float32, degrees)
5. `dist_to_delhi_centroid_km` (float32, km)
6. `nct_overlap_fraction` (float32, [0, 1])
7. `sin_doy` (float32, [-1, 1])
8. `cos_doy` (float32, [-1, 1])
9. `sin_month` (float32, [-1, 1])
10. `cos_month` (float32, [-1, 1])
11. `sin_dow` (float32, [-1, 1])
12. `cos_dow` (float32, [-1, 1])
13. `is_weekend` (int8, {0, 1})
14. `season_Winter` (int8, {0, 1})
15. `season_Pre_Monsoon` (int8, {0, 1})
16. `season_Monsoon` (int8, {0, 1})
17. `merra2_pblh_overpass` (float32, meters)
18. `merra2_t2m_overpass` (float32, Kelvin)
19. `merra2_u10m_overpass` (float32, m/s)
20. `merra2_v10m_overpass` (float32, m/s)
21. `merra2_wind_speed_overpass` (float32, m/s)
22. `merra2_wind_direction_from_deg` (float32, degrees [0, 360), NaN for calm)
23. `merra2_wind_dir_sin` (float32, [-1, 1], NaN for calm)
24. `merra2_wind_dir_cos` (float32, [-1, 1], NaN for calm)
25. `merra2_ventilation_index` (float32, $\text{m}^2/\text{s}$)
26. `merra2_rh_overpass` (float32, %)
27. `merra2_qv2m_overpass` (float32, kg/kg)
28. `merra2_ps_overpass` (float32, Pa)
29. `merra2_pblh_daily_mean` (float32, meters)
30. `merra2_t2m_daily_mean` (float32, Kelvin)
31. `merra2_wind_speed_daily_mean` (float32, m/s)
32. `modis_mean_aod_047` (float32, dimensionless)
33. `modis_mean_aod_055` (float32, dimensionless)
34. `modis_angstrom_exponent_470_550` (float32, dimensionless, NaN if non-positive)
35. `modis_valid_coverage_fraction` (float32, [0, 1])
36. `modis_valid_passes_count` (int8, count)
37. `s5p_area_weighted_no2_mol_m2` (float32, $\text{mol}/\text{m}^2$)
38. `s5p_valid_coverage_fraction` (float32, [0, 1])
39. `s5p_contributing_footprints_count` (float32, count)
40. `s5p_mean_qa` (float32, [0.75, 1.0])
41. `is_observed_modis` (int8, {0, 1})
42. `modis_missing_cloud_screened` (int8, {0, 1})
43. `modis_missing_no_swath` (int8, {0, 1})
44. `is_observed_s5p` (int8, {0, 1})
45. `s5p_missing_cloud_screened` (int8, {0, 1})
46. `s5p_missing_orbital_gap` (int8, {0, 1})

---

## 4. Strict Target Isolation & Adversarial Rejection Audit

To prevent subtle target leakage, the feature extraction pipeline strictly enforces an allowlist approach.
- Target columns (`target_aqi_overpass`, `target_aqi_overpass_category`, `target_aqi_daily_mean`, `target_aqi_daily_category`) are barred from entering $X$.
- Station identification columns (`station_id`, `station_name`, `associated_cell_id`, `hosting_stations_count`, `station_ids_list`) are strictly barred from $X$.
- **Adversarial Leakage Test:** Deliberately attempting to inject target or station metadata columns into $X$ is caught and rejected by automated assertion in `test_09_strict_target_isolation_and_adversarial_rejection`.

---

## 5. Fold-Isolated Imputation & Scaling Architecture

To support both native-NaN gradient boosting trees and dense matrix architectures without leakage:
1. **Primary Dataset Format:** Native-NaN Parquet.
2. **Dense Matrix Scalers:** Persisted in `data/processed/train_ready/fold_imputation_scalers.json`.
   - For each of the 5 cross-validation folds in Protocol A:
     - Training fold ($\text{cv} \ne k$) samples ($N \approx 9,644$ to $9,869$) are subsetted.
     - Feature medians, means, and standard deviations are fitted **STRICTLY on the training fold**.
     - Test fold ($\text{cv} == k$) samples ($N \approx 2,334$ to $2,559$) are transformed using the fitted training parameters.
     - Zero test sample observations contribute to imputer statistics.

---

## 6. Cryptographic Dataset Freeze Hashes (SHA-256)

All dataset files, feature metadata, schema manifests, imputation scalers, and source split dependencies have been cryptographically hashed and sealed in `data/processed/train_ready/dataset_hashes.sha256`:

```
# Checkpoint 3-G (CP3-G) Cryptographic Dataset Freeze Hashes
# Generated: 2026-11-16T16:41:16.222374
# Git Baseline Commit: 68f74df8cdedd455576712d3c3b8af3ea7772b4f

fef9acdaea2fb34071f4c701f5f388784f14d5ffdb46fbd6a5aa7a85c9ba8b81  data/processed/train_ready/delhi_staml_training_dataset.parquet
651c08c849d6661fbce2206c6cbec8ab04c2889b8d11474e2ed6e367c169a712  data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet
22ab97277f781020ca87013d70599a293dc212fb9403f469e1271f3c91f22429  data/processed/train_ready/feature_metadata.json
76d4439c20c9d0cfcb3e2797f133d2f86fd768d460120c7e685e509615148195  data/processed/train_ready/schema_manifest.json
8b0ac6f904ca6fa17a85e6b8388283ad6d74bd699cf5889c4c6cb9eba2da5ffd  data/processed/train_ready/fold_imputation_scalers.json
bbb22c6dd587430e8f280e3c9c9a0788d900cb0439fb630aa27c439584648902  data/processed/evaluation/spatial_cv_splits.parquet
792ae273da9371703df7d9c33e1b609aaf8e5fb8d154d04f08e716da1f14bf95  data/processed/evaluation/station_grouped_splits.parquet
66ec468648e5162eb040e81b743fe60124919cf867f26e1a8b7da28e00124482  data/processed/evaluation/spatial_block_splits.parquet
b74da7fff19dc4fe5088b84b4d65f048b7ca6ea246069de478113afe6b2be16c  data/processed/evaluation/buffered_holdout_splits.parquet
b6419b0afe0a4ff83110bd7fda7b6bb13d1cbde81911e27c9db0e05c70b8c059  data/processed/evaluation/temporal_holdout_splits.parquet
835aae3fe9229e102f33d12230c9f05996c02a6ffcae81170fc0bbfe278b1902  data/processed/master_panel/master_analytical_panel_2023.parquet
```

---

## 7. Automated Validation & Unit Test Suite Results

### CP3-G Dedicated Validation Suite (`validate_cp3g_dataset_freeze.py`): 13 / 13 PASS
- [PASS] Check 01 - Cardinality & Completeness: 12,203 training rows, 1,137,340 inference rows.
- [PASS] Check 02 - Primary Key Uniqueness: 0 duplicate keys in both tables.
- [PASS] Check 03 - Target Preservation: Max diff vs CP3-F.1 = $0.000000$.
- [PASS] Check 04 - Fold & Collocation Lock: 100% identical fold and block memberships.
- [PASS] Check 05 - Strict X/y Isolation: 46 clean features, 0 target leaks.
- [PASS] Check 06 - Schema Parity: Training $X$ and Inference $X$ match in name, order, and dtype.
- [PASS] Check 07 - Meteorological Wind Convention: Verified on cardinal directions; calm produces NaN.
- [PASS] Check 08 - Ventilation Index Physical Bounds: $100\%$ positive, finite, and admissible.
- [PASS] Check 09 - Angstrom Exponent Verification: Matches manual hand calculation; zero AOD gives NaN.
- [PASS] Check 10 - Missingness Indicators vs Source QA: Verified against retrieval quality flags.
- [PASS] Check 11 - Fold-Isolated Imputation: 5 folds isolated with non-empty parameters.
- [PASS] Check 12 - Adversarial Leakage Rejection: Attempted injection caught and rejected.
- [PASS] Check 13 - SHA-256 Hash Reproducibility: All 11 files verified against hash manifest.

### Full Repository Test Suite (`python -m unittest discover tests`): 88 / 88 PASS (100%)
- Ran 88 tests in 10.852s across all checkpoints:
  - `tests/test_cp3a_master_grid.py`: **10 / 10 PASS**
  - `tests/test_cp3b_satellite_attribution.py`: **10 / 10 PASS**
  - `tests/test_cp3b1_footprint_recovery.py`: **9 / 9 PASS**
  - `tests/test_cp3c_ground_targets.py`: **10 / 10 PASS**
  - `tests/test_cp3d_merra2_attribution.py`: **11 / 11 PASS**
  - `tests/test_cp3e_master_panel.py`: **11 / 11 PASS**
  - `tests/test_cp3f_evaluation_protocols.py`: **16 / 16 PASS**
  - `tests/test_cp3g_feature_freeze.py`: **11 / 11 PASS**
  - **Total:** **88 / 88 tests PASSING ($100\%$)**

---

## 8. Remaining Limitations & Boundary Conditions

1. **Unmonitored Region Generalization:** The training dataset covers only the 36 monitored grid cells inside Delhi NCT. Models trained in CP4 will predict onto the full 3,116-cell grid using spatial transferability learned under Protocol A and Protocol B.
2. **Missing Satellite Observations:** MODIS has $43.2\%$ clear-sky coverage and Sentinel-5P has $71.1\%$ clear-sky coverage in the training set. Tree models will utilize native NaN branch splitting, while dense architectures must use the fold-isolated imputed matrix.
3. **No Target Leakage Guarantee:** Features are guaranteed to be target-free. Future air quality forecasts cannot use contemporaneous satellite or meteorology unless those features are forecasted or lagged.

---

## 9. Pre-Push Readiness & Git Governance Verification

- **Current Approved Baseline:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f` (`main`, clean tracked tree)
- **Git Commits / Pushes:** Exactly **0 commits, 0 pushes**.
- **Execution Boundary:** CP3-G implementation, feature engineering, dataset freeze, and validation are fully complete. CP4 (model training) remains strictly held.
