# Data Dictionary & Feature Inventory — Checkpoint 3-G (CP3-G)
## Canonical Predictor Features for Spatio-Temporal Air Quality Modeling in Delhi NCT
**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023)  
**Version:** `1.0.0-frozen`  
**Git Baseline Commit:** `68f74df8cdedd455576712d3c3b8af3ea7772b4f`  
**Coordinate Reference System (CRS):** MODIS Sinusoidal Tile h24v06 (Units: Meters)  
**Total Canonical Predictor Features:** **46 Features** (35 continuous float32, 11 discrete int8)

---

## 1. Feature Architecture Overview

The canonical feature set $X$ consists of 46 strictly allowlisted environmental, meteorological, aerosol, trace-gas, temporal, and spatial predictors.  
**Strict Target Isolation Invariant:** Zero ground target measurements (`target_aqi_overpass`, `target_aqi_overpass_category`), zero station metadata (`station_id`, `station_name`, `hosting_stations_count`), and zero spatial interpolation outputs (IDW) exist within this feature set.

```
Total Predictor Features: 46
├── Spatial & Geometry             : 6 features
├── Temporal & Calendar            : 10 features
├── Atmospheric Reanalysis (MERRA-2): 15 features
├── Satellite Aerosols (MODIS MAIAC): 5 features
├── Satellite Trace Gas (TROPOMI)   : 4 features
└── QA & Missingness Indicators    : 6 features
```

---

## 2. Canonical Predictor Feature Catalog

| Index | Feature Column Name | Category | Primary Source | Physical Units | Mathematical Formula / Derivation | Valid Bounds | Training Null (%) | Inference Null (%) |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **1** | `sinu_x_m` | Spatial | Master Grid CP3-A | Meters ($m$) | MODIS Sinusoidal projected Easting | $[7.48\times 10^6, 7.57\times 10^6]$ | $0.00\%$ | $0.00\%$ |
| **2** | `sinu_y_m` | Spatial | Master Grid CP3-A | Meters ($m$) | MODIS Sinusoidal projected Northing | $[3.15\times 10^6, 3.22\times 10^6]$ | $0.00\%$ | $0.00\%$ |
| **3** | `centroid_lat` | Spatial | Master Grid CP3-A | Degrees (°N) | WGS-84 grid cell centroid latitude | $[28.35, 28.92]$ | $0.00\%$ | $0.00\%$ |
| **4** | `centroid_lon` | Spatial | Master Grid CP3-A | Degrees (°E) | WGS-84 grid cell centroid longitude | $[76.84, 77.38]$ | $0.00\%$ | $0.00\%$ |
| **5** | `dist_to_delhi_centroid_km` | Spatial | Delhi Boundary | Kilometers ($km$) | $\frac{1}{1000}\sqrt{(X - X_c)^2 + (Y - Y_c)^2}$ ($X_c=7525453, Y_c=3185015$) | $[0.0, 50.0]$ | $0.00\%$ | $0.00\%$ |
| **6** | `nct_overlap_fraction` | Spatial | Delhi Boundary | Dimensionless | Fraction of cell area inside Delhi NCT polygon | $[0.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **7** | `sin_doy` | Temporal | Calendar | Dimensionless | $\sin(2\pi \cdot \text{DOY} / 365.25)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **8** | `cos_doy` | Temporal | Calendar | Dimensionless | $\cos(2\pi \cdot \text{DOY} / 365.25)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **9** | `sin_month` | Temporal | Calendar | Dimensionless | $\sin(2\pi \cdot \text{Month} / 12.0)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **10** | `cos_month` | Temporal | Calendar | Dimensionless | $\cos(2\pi \cdot \text{Month} / 12.0)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **11** | `sin_dow` | Temporal | Calendar | Dimensionless | $\sin(2\pi \cdot \text{DOW} / 7.0)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **12** | `cos_dow` | Temporal | Calendar | Dimensionless | $\cos(2\pi \cdot \text{DOW} / 7.0)$ | $[-1.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **13** | `is_weekend` | Temporal | Calendar | Binary integer | $1$ if Saturday or Sunday; $0$ otherwise | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **14** | `season_Winter` | Temporal | Meteorology | Binary integer | $1$ if January or February; $0$ otherwise | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **15** | `season_Pre_Monsoon` | Temporal | Meteorology | Binary integer | $1$ if March, April, or May; $0$ otherwise | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **16** | `season_Monsoon` | Temporal | Meteorology | Binary integer | $1$ if June, July, August, or September; $0$ otherwise | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **17** | `merra2_pblh_overpass` | Meteorology | NASA MERRA-2 | Meters ($m$) | Bilinear interpolated boundary layer height at 13:00 IST | $[150.0, 5000.0]$ | $0.00\%$ | $0.00\%$ |
| **18** | `merra2_t2m_overpass` | Meteorology | NASA MERRA-2 | Kelvin ($K$) | 2m air temperature at 13:00 IST | $[275.0, 325.0]$ | $0.00\%$ | $0.00\%$ |
| **19** | `merra2_u10m_overpass` | Meteorology | NASA MERRA-2 | $m/s$ | 10m Eastward wind component at 13:00 IST | $[-15.0, 15.0]$ | $0.00\%$ | $0.00\%$ |
| **20** | `merra2_v10m_overpass` | Meteorology | NASA MERRA-2 | $m/s$ | 10m Northward wind component at 13:00 IST | $[-15.0, 15.0]$ | $0.00\%$ | $0.00\%$ |
| **21** | `merra2_wind_speed_overpass`| Meteorology | NASA MERRA-2 | $m/s$ | $\sqrt{U_{10}^2 + V_{10}^2}$ | $[0.0, 25.0]$ | $0.00\%$ | $0.00\%$ |
| **22** | `merra2_wind_direction_from_deg`| Meteorology | NASA MERRA-2 | Degrees (°) | $\text{degrees}(\text{atan2}(-U_{10}, -V_{10})) \pmod{360}$; NaN if $W < 0.1$ | $[0.0, 360.0)$ | $0.08\%$ | $0.06\%$ |
| **23** | `merra2_wind_dir_sin` | Meteorology | NASA MERRA-2 | Dimensionless | $\sin(\text{radians}(\theta_{\text{from}}))$; NaN if calm | $[-1.0, 1.0]$ | $0.08\%$ | $0.06\%$ |
| **24** | `merra2_wind_dir_cos` | Meteorology | NASA MERRA-2 | Dimensionless | $\cos(\text{radians}(\theta_{\text{from}}))$; NaN if calm | $[-1.0, 1.0]$ | $0.08\%$ | $0.06\%$ |
| **25** | `merra2_ventilation_index` | Meteorology | NASA MERRA-2 | $m^2/s$ | $\text{PBLH} \times \text{wind\_speed}$ (ventilation capacity proxy) | $[0.0, 100000.0]$ | $0.00\%$ | $0.00\%$ |
| **26** | `merra2_rh_overpass` | Meteorology | NASA MERRA-2 | Percent ($\%$) | 2m relative humidity derived from $T$, $q$, $P_s$ | $[0.0, 100.0]$ | $0.00\%$ | $0.00\%$ |
| **27** | `merra2_qv2m_overpass` | Meteorology | NASA MERRA-2 | $kg/kg$ | 2m water vapor specific humidity | $[0.0, 0.035]$ | $0.00\%$ | $0.00\%$ |
| **28** | `merra2_ps_overpass` | Meteorology | NASA MERRA-2 | Pascals ($Pa$) | Surface atmospheric pressure | $[95000.0, 102000.0]$ | $0.00\%$ | $0.00\%$ |
| **29** | `merra2_pblh_daily_mean` | Meteorology | NASA MERRA-2 | Meters ($m$) | 24-hour diurnal arithmetic mean PBLH | $[100.0, 4000.0]$ | $0.00\%$ | $0.00\%$ |
| **30** | `merra2_t2m_daily_mean` | Meteorology | NASA MERRA-2 | Kelvin ($K$) | 24-hour diurnal arithmetic mean 2m temperature | $[275.0, 325.0]$ | $0.00\%$ | $0.00\%$ |
| **31** | `merra2_wind_speed_daily_mean`| Meteorology| NASA MERRA-2 | $m/s$ | 24-hour diurnal arithmetic mean wind speed | $[0.0, 20.0]$ | $0.00\%$ | $0.00\%$ |
| **32** | `modis_mean_aod_047` | Satellite Aerosol | NASA MODIS MAIAC | Dimensionless | Mean aerosol optical depth at 470 nm blue band | $(0.0, 5.0]$ | $43.20\%$ | $43.96\%$ |
| **33** | `modis_mean_aod_055` | Satellite Aerosol | NASA MODIS MAIAC | Dimensionless | Mean aerosol optical depth at 550 nm green band | $(0.0, 5.0]$ | $43.20\%$ | $43.96\%$ |
| **34** | `modis_angstrom_exponent_470_550`| Satellite Aerosol| NASA MODIS MAIAC | Dimensionless | $-\frac{\ln(\text{AOD}_{470} / \text{AOD}_{550})}{\ln(470 / 550)}$; NaN if $\text{AOD} \le 0$ | $[0.5, 3.0]$ | $43.20\%$ | $43.96\%$ |
| **35** | `modis_valid_coverage_fraction`| Satellite Aerosol| NASA MODIS MAIAC | Dimensionless | Clear-sky pixel area fraction inside grid cell | $[0.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **36** | `modis_valid_passes_count` | Satellite Aerosol | NASA MODIS MAIAC | Count | Number of clear-sky satellite overpasses | $\{0, 1, 2, ...\}$ | $0.00\%$ | $0.00\%$ |
| **37** | `s5p_area_weighted_no2_mol_m2`| Satellite Trace Gas| ESA Sentinel-5P | $mol/m^2$ | Area-weighted tropospheric vertical column density | $[-10^{-4}, 10^{-3}]$ | $28.91\%$ | $30.16\%$ |
| **38** | `s5p_valid_coverage_fraction` | Satellite Trace Gas| ESA Sentinel-5P | Dimensionless | Geometric footprint area intersection fraction | $[0.0, 1.0]$ | $0.00\%$ | $0.00\%$ |
| **39** | `s5p_contributing_footprints_count`| Satellite Trace Gas| ESA Sentinel-5P | Count | Number of intersecting authentic L2 footprints | $\{0, 1, 2, ...\}$ | $0.00\%$ | $0.00\%$ |
| **40** | `s5p_mean_qa` | Satellite Trace Gas| ESA Sentinel-5P | Dimensionless | Mean retrieval quality flag ($\ge 0.75$ required) | $[0.75, 1.0]$ | $28.91\%$ | $30.16\%$ |
| **41** | `is_observed_modis` | QA Indicator | MODIS Provenance | Binary integer | $1$ if clear AOD observed; $0$ if cloud/swath gap | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **42** | `modis_missing_cloud_screened`| QA Indicator | MODIS Provenance | Binary integer | $1$ if missing specifically due to clouds | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **43** | `modis_missing_no_swath` | QA Indicator | MODIS Provenance | Binary integer | $1$ if missing due to orbital swath boundary | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **44** | `is_observed_s5p` | QA Indicator | S5P Provenance | Binary integer | $1$ if clear NO₂ observed ($\text{QA} \ge 0.75$) | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **45** | `s5p_missing_cloud_screened` | QA Indicator | S5P Provenance | Binary integer | $1$ if missing specifically due to clouds/QA | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |
| **46** | `s5p_missing_orbital_gap` | QA Indicator | S5P Provenance | Binary integer | $1$ if missing due to orbital edge/gap | $\{0, 1\}$ | $0.00\%$ | $0.00\%$ |

---

## 3. Physical Interpretations & Scientific Governance

1. **Meteorological Wind-From Direction Convention:**
   - Evaluated as $\theta_{\text{from}} = \text{degrees}(\text{atan2}(-U_{10}, -V_{10})) \pmod{360}$.
   - For calm wind conditions ($W < 0.1\text{ m/s}$), wind direction is physically undefined and strictly set to `NaN` (not an arbitrary $0^\circ$, which would falsely indicate wind coming from the North).
2. **Atmospheric Ventilation Index ($\text{VI}$):**
   - $\text{VI} = \text{PBLH} \times W \quad [\text{m}^2/\text{s}]$.
   - Serves as an atmospheric transport and dispersion capacity proxy. It must not be interpreted as direct particulate matter concentration or AQI.
3. **Angstrom Exponent Proxy ($\alpha_{470-550}$):**
   - Represents the spectral slope of aerosol optical depth between $470\text{ nm}$ and $550\text{ nm}$.
   - Angstrom exponent describes aerosol optical spectral dependence and is a qualitative proxy for particle-size distribution. It does not independently establish aerosol chemical composition or combustion origin.
   - Strictly computed when both $\text{AOD}_{470} > 0$ and $\text{AOD}_{550} > 0$. Any non-positive or missing value produces `NaN`. Zero epsilon substitution is strictly prohibited.
4. **Zero Silent Imputation Policy:**
   - In both `delhi_staml_training_dataset.parquet` and `delhi_staml_full_grid_inference_2023.parquet`, all features are persisted with **Native NaNs**.
   - Tree-based architectures (XGBoost, LightGBM, CatBoost) process Native NaNs directly without synthetic distortion.
   - For dense algorithms requiring complete arrays (Random Forest, Neural Networks), imputation parameters are persisted in `fold_imputation_scalers.json` and fitted strictly on training folds.
