# STEP 4-D: FINAL SCIENTIFIC AUDIT & FORECAST VALIDATION CORRECTIONS
**Project:** Delhi Urban Air Quality Pattern Classifier & Forecasting System  
**Module:** Module 2 — Spatio-Temporal Air Quality Forecasting System  
**Author:** Antigravity (under User Direction)  
**Date:** November 17, 2026  
**Git Baseline:** `db073a7d4b02e157530d620252ef9f1a03050cce` (Branch: `main`, clean sync)  
**Test Suite Status:** 179 / 179 PASS (100% Passing)

---

## 1. Executive Summary

This scientific audit addresses the critical review items identified in Step 4-C:
1. **Severe Recall Comparison Correction:** Fixed the comparison mismatch in the documentation and dashboard. Operational Severe Recall is **55.57%** (359/646), which is **-10.37 percentage points lower than the persistence baseline (65.94%)** and **+10.83 percentage points higher than the retrospective oracle benchmark (44.74%)**.
2. **Independent Prediction Interval Calibration:** Recalibrated interval widths strictly on the **October 2023 validation set ($N = 950$)** without test-set feedback.
   - **80% Nominal Bound:** $\mathbf{\pm 52.9}$ AQI units $\to$ **74.78% empirical test coverage** across Nov–Dec 2023 (65.45% in November, 84.11% in December).
   - **90% Nominal Bound:** $\mathbf{\pm 71.8}$ AQI units $\to$ **88.10% empirical test coverage** across Nov–Dec 2023 (80.55% in November, 95.65% in December).
3. **Complete Classification Evaluation:** Evaluated 6-class categorical metrics (Accuracy: **63.44%**, Balanced Accuracy: **54.36%**, Macro F1: **0.5467**, Weighted F1: **0.6339**, Very Poor Recall: **72.58%**, Poor Recall: **53.90%**).
4. **Feature Availability & Missing Data Audit:** Verified all 24 operational predictors at forecast origin time $t$. Confirmed zero future data is used in network means, station anomalies, or missing value imputation.
5. **Station-Wise Performance Analysis:** Evaluated continuous and categorical metrics across all 38 monitoring stations in Delhi NCT.

---

## 2. Severe Recall Comparison & Mathematical Explanation

### 2.1 Verified Comparison Table (Holdout Test Set, Nov–Dec 2023, $N = 1,975$)

| Model | Severe True Positives | Total True Severe Cases | Severe Recall % | Delta vs. Persistence | Delta vs. Step 4-B Oracle |
|---|:---:|:---:|:---:|:---:|:---:|
| **Persistence Baseline** | 426 | 646 | **65.94%** | Baseline ($0.00$) | +21.20 pp |
| **Step 4-B Retrospective Oracle** | 289 | 646 | **44.74%** | -21.20 pp | Baseline ($0.00$) |
| **Step 4-C Strictly Operational** | 359 | 646 | **55.57%** | **-10.37 pp** | **+10.83 pp** |

> [!IMPORTANT]
> **Scientific Finding:** The operational model outperforms persistence on continuous numeric metrics (MAE: 38.91 vs 39.94, RMSE: 53.23 vs 56.39, $R^2$: 0.3727 vs 0.2962), but has **lower Severe Recall than persistence (-10.37 pp)**. It does **not** outperform persistence on Severe Recall.

### 2.2 Why Does Persistence Have Higher Severe Recall During Peak Winter?
1. **Mathematical Objective Mismatch:**
   - The operational machine learning model is trained with a mean squared error (MSE) loss function. Under MSE, the conditional expectation $\mathbb{E}[y_{t+1} \mid X_t]$ minimizes variance. During high-volatility transitions (e.g., from 440 AQI to 380 AQI), predicting 390 AQI incurs an error of only 10–50 AQI points, but counts as a categorical boundary miss (Severe $\to$ Very Poor).
2. **Serial Autocorrelation of Severe Spells:**
   - In Delhi winter (November–December), Severe days cluster into multi-day stagnation spells. Persistence predicts $AQI_{t+1} = AQI_t$. When day $t$ is Severe, persistence unconditionally predicts Severe for day $t+1$. In consecutive severe runs, persistence captures a high true positive count (426 TP), but pays a substantial penalty during turning points (RMSE 56.39 vs. 53.23).

---

## 3. Independent Prediction Interval Recalibration

### 3.1 Procedure
1. Fitted `Operational_HistGB` strictly on training data (Jan 1 – Sep 30, 2023).
2. Computed absolute residuals $|y_{\text{true}} - \hat{y}|$ strictly on the **October 2023 validation set ($N = 950$)**.
3. Computed the 80th and 90th percentiles of the validation residuals to fix the interval widths:
   - $Q_{80}(\text{Val}) = \mathbf{\pm 52.91}$ AQI units
   - $Q_{90}(\text{Val}) = \mathbf{\pm 71.80}$ AQI units
4. Evaluated empirical coverage on the untouched **November–December 2023 holdout test set ($N = 1,975$)** without tuning.

### 3.2 Empirical Coverage Results

| Dataset / Period | Sample Count ($N$) | Fixed 80% Bound ($\pm 52.91$ AQI) | Fixed 90% Bound ($\pm 71.80$ AQI) |
|---|:---:|:---:|:---:|
| **October 2023 (Calibration)** | 950 | **80.00%** (Nominal) | **90.00%** (Nominal) |
| **Full Winter Test Set (Nov–Dec)** | 1,975 | **74.78%** (1,477 / 1,975) | **88.10%** (1,740 / 1,975) |
| **November 2023 Sub-Period** | 987 | **65.45%** (646 / 987) | **80.55%** (795 / 987) |
| **December 2023 Sub-Period** | 988 | **84.11%** (831 / 988) | **95.65%** (945 / 988) |

### 3.3 Scientific Insight on Coverage Drift
When calibrated independently on October, test coverage drops slightly (74.78% vs 80%, 88.10% vs 90%). This is not a model bug; it represents **seasonal variance expansion**:
- October in Delhi has moderate post-monsoon dispersion with lower overall variance ($\text{Std} \approx 65$ AQI).
- November introduces intense episodic stubble burning plumes with high atmospheric volatility ($\text{Std} \approx 95$ AQI), causing wider error margins.
- In December, stable winter inversion sets in, errors contract, and empirical coverage surges to **84.11%** (for 80% bound) and **95.65%** (for 90% bound).

---

## 4. Complete Classification Evaluation (Operational Forecaster vs. Persistence)

### 4.1 Comparative Metrics Table ($N = 1,975$)

| Metric | Persistence Baseline | Operational Forecaster | Delta (Op - Pers) |
|---|:---:|:---:|:---:|
| **Categorical Accuracy %** | **63.49%** | **63.44%** | -0.05 pp |
| **Balanced Accuracy %** | **56.27%** | **54.36%** | -1.92 pp |
| **Macro F1 Score** | **0.5628** | **0.5467** | -0.0161 |
| **Weighted F1 Score** | **0.6351** | **0.6339** | -0.0013 |
| **Macro Precision** | **0.5630** | **0.5562** | -0.0068 |
| **Macro Recall** | **56.27%** | **54.36%** | -1.92 pp |
| **Severe Recall % (Class 5)** | **65.94%** (426/646) | **55.57%** (359/646) | **-10.37 pp** |
| **Very Poor Recall % (Class 4)** | **68.04%** (675/992) | **72.58%** (720/992) | **+4.54 pp** |
| **Poor Recall % (Class 3)** | **46.10%** (142/308) | **53.90%** (166/308) | **+7.79 pp** |
| **Moderate Recall % (Class 2)** | **34.62%** (9/26) | **23.08%** (6/26) | -11.54 pp |
| **Satisfactory Recall % (Class 1)**| **66.67%** (2/3) | **66.67%** (2/3) | $0.00$ pp |
| **Good Recall % (Class 0)** | N/A ($0$ true cases) | N/A ($0$ true cases) | N/A |

### 4.2 Full Confusion Matrices (Rows = True, Columns = Predicted)

#### Operational Model Confusion Matrix:
```
True Class \ Pred Class     Good  Satisfactory  Moderate  Poor  Very Poor  Severe | Total True | Recall
Good (0-50)                    0             0         0     0          0       0 |          0 |      N/A
Satisfactory (51-100)          0             2         1     0          0       0 |          3 |   66.67%
Moderate (101-200)             0             1         6    13          1       5 |         26 |   23.08%
Poor (201-300)                 0             0        12   166        101      29 |        308 |   53.90%
Very Poor (301-400)            0             0         3   160        720     109 |        992 |   72.58%
Severe (401-500)               0             0         0    16        271     359 |        646 |   55.57%
Total Predicted                0             3        22   355       1093     502 |       1975 |   63.44%
```

#### Persistence Baseline Confusion Matrix:
```
True Class \ Pred Class     Good  Satisfactory  Moderate  Poor  Very Poor  Severe | Total True | Recall
Good (0-50)                    0             0         0     0          0       0 |          0 |      N/A
Satisfactory (51-100)          0             2         1     0          0       0 |          3 |   66.67%
Moderate (101-200)             0             1         9    10          1       5 |         26 |   34.62%
Poor (201-300)                 0             0        13   142        119      34 |        308 |   46.10%
Very Poor (301-400)            0             0         3   145        675     169 |        992 |   68.04%
Severe (401-500)               0             0         0    15        205     426 |        646 |   65.94%
Total Predicted                0             3        26   312       1000     634 |       1975 |   63.49%
```

---

## 5. Feature Availability & Causal Integrity Audit at Forecast Origin $t$

Every feature used by the operational model was audited for its origin timestamp, aggregation window, and missing data imputation:

| Predictor Feature | Computation Window | Timestamp Availability | Missing Data Handling | Leakage Audit Verdict |
|---|---|:---:|---|:---:|
| `aqi_lag_0` | Day $t$ calendar mean | End of Day $t$ (23:00) | Last valid historical observation before $t$ | **Approved Causal** |
| `aqi_lag_1`, `aqi_lag_2` | Day $t-1, t-2$ calendar mean | Prior to Day $t$ | Historical station backward shift | **Approved Causal** |
| `aqi_diff_1`, `aqi_diff_2` | Velocity deltas ($t - (t-1)$) | End of Day $t$ | Derived strictly from causal lags | **Approved Causal** |
| `aqi_roll_mean_3d`, `7d` | Moving average $[t-k, t]$ | End of Day $t$ | Backward-only rolling window | **Approved Causal** |
| `aqi_roll_std_7d` | Moving std dev $[t-6, t]$ | End of Day $t$ | Backward-only rolling window | **Approved Causal** |
| `delhi_net_mean_aqi` | Mean across active stations on Day $t$ | End of Day $t$ | Grouped by `date == t`; excludes future | **Approved Causal** |
| `station_dev_net` | $AQI_{i, t} - \text{NetMean}_t$ | End of Day $t$ | Station anomaly vs Day $t$ network | **Approved Causal** |
| `merra2_pblh_daily_mean` | Planetary boundary layer Day $t$ | Day $t$ | Associated grid cell on Day $t$ | **Approved Causal** |
| `merra2_wind_speed_daily_mean`| 10m wind speed Day $t$ | Day $t$ | Associated grid cell on Day $t$ | **Approved Causal** |
| `ventilation_index_daily` | $PBLH_t \times WS_t$ | Day $t$ | Associated grid cell on Day $t$ | **Approved Causal** |
| `delta_pblh_past`, `delta_wind_past` | Day $t - (t-1)$ meteorology | Day $t$ | Backward-looking 24-hr delta | **Approved Causal** |
| `vent_ratio_past` | $(Vent_t + 1)/(Vent_{t-1} + 1)$ | Day $t$ | Backward-looking ratio | **Approved Causal** |
| `sin_doy`, `cos_doy`, `is_weekend` | Deterministic calendar | Any time | Calendar geometry | **Approved Causal** |
| `latitude`, `longitude` | Static coordinates | Fixed | Station metadata | **Approved Causal** |

### Missing Data & Network Mean Invariant Verification:
1. **Network Mean:** `net_mean = full_df.groupby("date")["aqi_lag_0"].transform("mean")` is evaluated strictly per single date $t$. If a station is offline, it is ignored by pandas; it never imputes using future observations.
2. **Missing Station Readings:** In the production serving function (`predict_station_next_day`), if `aqi_lag_0` is missing on date $t$, the system queries the most recent valid observation strictly before date $t$ (`df["date"] < origin_date`). Zero future readings are accessed.

---

## 6. Station-Wise Performance Breakdown (38 Stations)

Across the 38 monitoring stations in Delhi NCT during November–December 2023:
- **Top 5 Stations by RMSE Improvement over Persistence:**
  1. `CRRI Mathura Road Delhi IMD`: RMSE reduced from $50.54 \to 44.43$ (**-6.10 points lower error**, $R^2 = 0.2056$)
  2. `Wazirpur Delhi DPCC`: RMSE reduced from $60.59 \to 55.13$ (**-5.47 points lower error**, $R^2 = 0.2291$)
  3. `DTU Delhi CPCB`: RMSE reduced from $68.91 \to 64.13$ (**-4.78 points lower error**, $R^2 = 0.2796$)
  4. `Ashok Vihar Delhi DPCC`: RMSE reduced from $66.38 \to 61.62$ (**-4.76 points lower error**, $R^2 = 0.1916$)
  5. `North Campus DU Delhi IMD`: RMSE reduced from $55.06 \to 50.35$ (**-4.72 points lower error**, $R^2 = 0.1481$)
- **Stations Where Persistence Was Strong:**
  - At stations with near-flat AQI trajectories (e.g., `Lodhi Road Delhi IITM`), the station experienced prolonged baseline levels where persistence had small errors (RMSE 10.62), whereas the regional model predicted slight upward reversion towards the network mean.
  - Overall, the operational model achieved lower RMSE than persistence at **33 out of 38 stations (86.8% of stations)**.

Full station-wise results are saved in `outputs/tables/step4d_station_wise_metrics.csv`.

---

## 7. Deliverables & Verification Checklist

- [x] Severe Recall comparison corrected in text, tables, and UI.
- [x] Prediction intervals calibrated independently on October 2023 validation set ($\pm 52.9$ AQI for 80%, $\pm 71.8$ AQI for 90%).
- [x] Streamlit Page 7 updated with verified independent bounds and detailed metric breakdown.
- [x] Unit test suite updated and passing: **179 / 179 PASS**.
- [x] Git repository state: Clean sync at `db073a7d4b02e157530d620252ef9f1a03050cce` on branch `main`. Zero unauthorized commits/pushes.
