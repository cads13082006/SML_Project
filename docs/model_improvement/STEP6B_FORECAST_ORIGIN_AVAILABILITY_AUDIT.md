# STEP 6-B: FORECAST-ORIGIN AVAILABILITY AUDIT & CAUSAL INTEGRITY PROTOCOL
**Project:** Delhi Urban Air Quality Pattern Classifier & Forecasting System  
**Module:** Module 2 — Multi-Year Spatio-Temporal Air Quality Forecaster  
**Author:** Antigravity (under User Direction)  
**Date:** November 17, 2026  
**Status:** Phase D & E Audit Completed (Pre-Training Clearance Gate)  
**Git Baseline:** `db073a7d4b02e157530d620252ef9f1a03050cce` (Branch: `main`, clean sync)  
**Test Suite Status:** 179 / 179 PASS (100% Passing)

---

## 1. Executive Summary

This audit constitutes Phase D and Phase E of **Step 6: Multi-Year CPCB Forecaster Improvement**. It establishes an uncompromising causal boundary for live, operational next-day air quality forecasting, examining feature latency, publication timetables, and multi-year evaluation design.

### Crucial Scientific Verdict:
> [!CRITICAL]
> **NASA MERRA-2 Reanalysis Latency Disqualification for Live Operational Setup:**
> - NASA GMAO MERRA-2 atmospheric reanalysis is a **retrospective assimilation product** with an official publication latency of **approximately 3 weeks** after the end of the observation month.
> - **Operational Consequence:** Even day-$t$ MERRA-2 meteorological features (`merra2_pblh_daily_mean`, `merra2_wind_speed_daily_mean`, `ventilation_index_daily`, `merra2_t2m_daily_mean`, `merra2_rh_overpass`) **do not exist** at forecast issue time $t_{\text{issue}}$ (end of day $t$).
> - Claiming day-$t$ MERRA-2 as "strictly operational" was a scientific oversight in Step 4-C. In a true live operational setup, delayed reanalysis cannot be downloaded at midnight of day $t$.
> - **Step 6 Mandate:**
>   1. **Strictly Operational Multi-Year Model:** Must be stripped of **ALL MERRA-2 features** (both $t$ and $t+1$), relying purely on genuinely available causal predictors (station AQI lags, velocity momentum, rolling statistics, regional network aggregates, calendar harmonics, and spatial coordinates).
>   2. **Retrospective Research Benchmark:** Will preserve MERRA-2 reanalysis (both day $t$ and day $t+1$) as an academic upper-bound benchmark to quantify the value of atmospheric data if an operational numerical weather prediction (NWP) model (e.g. IMD WRF) were coupled in the future.

---

## 2. Phase D: Forecast-Origin Availability & Latency Audit

### 2.1 Formal Operational Forecast Timeline
To eliminate temporal ambiguity, the operational lifecycle of a 1-day ahead forecast is defined as follows:

```
Day t: 00:00:00 IST                                Day t: 23:59:59 IST                 Day t+1: 23:59:59 IST
|---------------------------------------------------|-----------------------------------|
                Observation Day t                   Forecast Origin Time (t_issue)       Target Day t+1
         (Continuous CAAQMS Hourly Feeds)            Model Inference Executed        (Future Calendar AQI)
```

1. **Forecast Issue Time ($t_{\text{issue}}$):**
   - Scheduled at **23:59:59 IST on calendar day $t$** (or 00:15:00 IST on morning of day $t+1$).
   - At this moment, all 24 hourly readings $[h_0, \dots, h_{23}]$ for day $t$ have been recorded.
2. **Target Prediction Window ($t+1$):**
   - Covers the subsequent 24-hour calendar window: **00:00:00 IST to 23:59:59 IST on day $t+1$**.

---

### 2.2 Predictor-by-Predictor Latency & Causal Audit Table

| Feature Category | Specific Predictor Names | Data Source | Timestamp Availability at $t_{\text{issue}}$ | Genuinely Available at $t_{\text{issue}}$? | Operational Status in Step 6 |
|---|---|---|:---:|:---:|:---:|
| **Station Lags** | `aqi_lag_0` ($AQI_t$) | CAAQMS Ground | Day $t$ (23:00 IST) | **Yes** ($\le 15$ min latency) | **APPROVED OPERATIONAL** |
| | `aqi_lag_1` ($AQI_{t-1}$) | CAAQMS Ground | Day $t-1$ | **Yes** | **APPROVED OPERATIONAL** |
| | `aqi_lag_2` ($AQI_{t-2}$) | CAAQMS Ground | Day $t-2$ | **Yes** | **APPROVED OPERATIONAL** |
| **Momentum** | `aqi_diff_1` ($AQI_t - AQI_{t-1}$) | Derived | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| | `aqi_diff_2` ($AQI_{t-1} - AQI_{t-2}$) | Derived | Day $t-1$ | **Yes** | **APPROVED OPERATIONAL** |
| | `aqi_accel` ($\Delta_1 - \Delta_2$) | Derived | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| **Rolling Stats** | `aqi_roll_mean_3d`, `7d` | Derived ($[t-k, t]$) | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| | `aqi_roll_std_7d` | Derived ($[t-6, t]$) | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| | `aqi_roll_min_7d`, `max_7d` | Derived ($[t-6, t]$) | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| **Network State** | `delhi_net_mean_aqi` | Regional Active Mean | Day $t$ (23:00 IST) | **Yes** (Across reporting sites) | **APPROVED OPERATIONAL** |
| | `station_dev_net` | Station Anomaly vs Net | Day $t$ (23:00 IST) | **Yes** | **APPROVED OPERATIONAL** |
| **Calendar/Spatial**| `sin_doy`, `cos_doy` | Calendar Geometry | Deterministic | **Yes** | **APPROVED OPERATIONAL** |
| | `sin_month`, `cos_month` | Calendar Geometry | Deterministic | **Yes** | **APPROVED OPERATIONAL** |
| | `day_of_week`, `is_weekend` | Calendar Geometry | Deterministic | **Yes** | **APPROVED OPERATIONAL** |
| | `latitude`, `longitude` | Metadata | Fixed | **Yes** | **APPROVED OPERATIONAL** |
| **Meteorology ($t$)**| `merra2_pblh_daily_mean` | NASA MERRA-2 | Day $t$ | ❌ **NO (3-Week Latency)** | ❌ **REMOVED FROM OPERATIONAL** |
| | `merra2_wind_speed_daily_mean` | NASA MERRA-2 | Day $t$ | ❌ **NO (3-Week Latency)** | ❌ **REMOVED FROM OPERATIONAL** |
| | `ventilation_index_daily` | NASA MERRA-2 | Day $t$ | ❌ **NO (3-Week Latency)** | ❌ **REMOVED FROM OPERATIONAL** |
| | `delta_pblh_past`, `delta_vent`| NASA MERRA-2 | Day $t$ | ❌ **NO (3-Week Latency)** | ❌ **REMOVED FROM OPERATIONAL** |
| **Future Weather** | `fcst_pblh_tp1`, `fcst_wind_tp1` | NASA MERRA-2 ($t+1$) | Day $t+1$ | ❌ **NO (Future Reanalysis)** | ❌ **REMOVED (Oracle Only)** |

---

### 2.3 Network Aggregate & Missing Data Rules
1. **Network Aggregates:**
   $$\text{delhi\_net\_mean\_aqi}_t = \frac{1}{|S_t|} \sum_{s \in S_t} \text{AQI}_{s, t}$$
   where $S_t$ is strictly the set of stations actively reporting valid data on date $t$. No forward imputation from $t+1$ or future dates is permitted.
2. **Missing Station Imputation Rule:**
   If station $i$ has an outage on day $t$ (`aqi_lag_0` is NaN):
   - The operational serving pipeline queries the **most recent valid observation strictly before date $t$** ($\max \{ \tau < t \mid \text{AQI}_{i, \tau} \text{ is valid} \}$).
   - If no historical reading exists within 7 days, it imputes using the Delhi network mean $\text{delhi\_net\_mean\_aqi}_t$.
   - **Zero future observations are ever accessed.**

---

## 3. Phase E: Multi-Year Temporal Split & Validation Design

### 3.1 Proposed Chronological Multi-Year Split

```
+------------------------------------+-----------------------+-----------------------+
|  Training Set: 2022 - 2023        |  Validation Set: 2024 |  Locked Test: 2025   |
|  ~25,000 station-days              |  ~13,000 station-days |  ~13,000 station-days |
|  Historical baseline patterns      |  Hyperparameter tuning|  Final verification   |
|  and multi-year momentum           |  & threshold selection|  (Untouched test set) |
+------------------------------------+-----------------------+-----------------------+
```

1. **Training Set (January 1, 2022 – December 31, 2023):**
   - Spans 2 full calendar years ($N \approx 25,000$ station-days).
   - Allows machine learning models to observe **two complete annual cycles**, including two full stubble burning and winter inversion seasons.
2. **Validation Set (January 1, 2024 – December 31, 2024):**
   - Spans 1 full calendar year ($N \approx 13,000$ station-days).
   - Used strictly for model architecture selection, hyperparameter tuning, cost-sensitive threshold calibration ($\tau$), and prediction interval calibration.
3. **Locked Holdout Test Set (January 1, 2025 – December 31, 2025):**
   - Spans 1 full calendar year ($N \approx 13,000$ station-days).
   - **Strict Invariant:** Evaluated only once final candidate models are frozen. No tuning or threshold adjustments based on 2025 test metrics.
4. **2026 Exclusion:**
   - 2026 is currently in progress, lacking an annual cycle and winter season. It is reserved exclusively for real-time inference demonstration.

---

### 3.2 Evaluation Metrics & Baseline Targets
Every candidate model in Step 6 must be evaluated against the **Persistence Baseline** on the exact same test samples across both parallel tasks:

#### Task 1: Numeric AQI Forecasting (Regression)
- **Primary Metric:** Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
- **Secondary Metric:** Coefficient of Determination ($R^2$).
- **Success Condition:** Must beat persistence MAE and RMSE across all 4 seasons (Winter, Pre-Monsoon, Monsoon, Post-Monsoon).

#### Task 2: AQI Category Forecasting (Classification)
- **Primary Metric:** Categorical Accuracy (%) and Balanced Accuracy (%).
- **Secondary Metrics:** Macro F1-score, Weighted F1-score, Severe Recall (Class 5), Very Poor Recall (Class 4).
- **Success Condition:** Must beat persistence categorical accuracy on the untouched 2025 test set without collapsing into single-class over-prediction.

---

## 4. Dual Model Architecture Strategy for Step 6

In accordance with user directives, two cleanly separated models will be built and maintained:

1. **Strictly Operational Multi-Year Forecaster (`Operational_MultiYear`):**
   - Features: Purely causal ground station lags, velocities, rolling statistics, network anomaly, calendar geometry, and coordinates.
   - **Zero MERRA-2 features (100% causal, zero latency issues).**
   - Deployable immediately into production environments with live telemetry.
2. **Retrospective Academic Oracle Benchmark (`Oracle_MultiYear`):**
   - Incorporates delayed MERRA-2 reanalysis (both day $t$ and day $t+1$).
   - Serves as an academic upper-bound benchmark quantifying the potential performance gain if operational NWP simulations (e.g. IMD WRF) were coupled.

---

## 5. Summary & Actionable Decision Gate

- [x] Operational forecast issue time defined ($t_{\text{issue}} = 23:59:59\text{ IST}$).
- [x] Causal latency of all features audited; MERRA-2 identified as retrospective-only due to 3-week publication latency.
- [x] Multi-year chronological split proposed (2022–2023 Train / 2024 Val / 2025 Test).
- [x] Strict separation established between Operational Model (ground features only) and Retrospective Oracle Benchmark.

*Awaiting user review and authorization of the Step 6A and Step 6B audits before initiating data acquisition and model training.*
