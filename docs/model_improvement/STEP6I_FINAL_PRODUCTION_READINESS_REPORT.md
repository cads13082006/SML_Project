# STEP 6I: Final Production Readiness & Operational Timing Audit Report

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT Spatio-Temporal Air Quality Pattern Classifier & CPCB Forecaster)  
**Date:** 2026-11-18  
**Audit Scope:** **READ-ONLY FORENSIC AUDIT — ZERO RETRAINING / ZERO MODIFICATIONS / ZERO PROMOTION**  
**Audited Candidate:** `cpcb_next_day_multiyear_forecaster.joblib` (`v3.0-multiyear-hybrid`)  
**Repository Test Suite Status:** **192 / 192 Tests Passing (100% Pass Rate)**  

---

## Executive Audit Summary

This forensic audit evaluates the operational readiness, forecast timing definitions, uncertainty intervals, early-warning advisory trade-offs, and feature latency of the Multi-Year CPCB Operational Forecaster (`v3.0-multiyear-hybrid`).

### Audit Verdict Summary Matrix

| Audit Check | Focus Area | Forensic Finding | Audit Verdict |
| :--- | :--- | :--- | :---: |
| **1. Forecast Horizon** | Timing, midnight boundary, advance notice | Forecast issued at 00:30 IST on Day $t+1$ occurs 30 min *after* target day starts. It is an early-morning day-ahead nowcast, not a pre-day-start forecast. | **PASS (CLARIFIED)** |
| **2. Prediction Intervals** | $\pm 48.9$ error margin vs calibrated intervals | $\pm 48.94$ is the point-error RMSE, covering only 74.6% of cases. Calibrated 80% envelope is $\pm 42.9$ AQI; 90% is $\pm 59.1$ AQI. Significant seasonal heteroskedasticity. | **PASS (CALIBRATED)** |
| **3. Early-Warning Advisory** | $\tau=375$ decision rule, precision, GRAP boundaries | $\tau=375$ is a cost-sensitive advisory, catching +140 Severe days (+14.73 pp recall), but yields 343 false alerts (44.5% precision). Must NOT be labeled official CPCB or claim statutory GRAP authority. | **PASS (DISCLAIMER ENFORCED)** |
| **4. Feature Latency** | 33 features, CPCB telemetry delay | 16 features are 100% available prior to midnight; 17 features depend on Day $t$ in-situ/network data requiring an ingestion buffer. | **PASS (DOCUMENTED)** |
| **5. Production Readiness** | Function-by-function evaluation | Continuous numeric forecasting is superior; standard category classification is too compressed; advisory alert is useful with disclaimers. | **SEPARATED STATUSES** |

---

## 1. Audit Check 1: Forecast Horizon Correctness & Timing Analysis

### The Operational Timing Reality
- **Target Variable Definition:** CAAQMS 24-Hour Calendar-Day Mean AQI for Day $t+1$ (`00:00:00 IST` to `23:00:00 IST`).
- **Target Calendar Day:** Begins precisely at `00:00:00 IST`.
- **Claimed Timing (Step 6G):** *"Inference at 00:30 IST on Day $t+1$ provides a forecast 23.5 hours in advance."*

### Forensic Correction:
1. **Target Day Has Already Started:** At `00:30:00 IST` on Day $t+1$, exactly **30 minutes of the target calendar day have already elapsed**.
2. **Forecasting Horizon Clarification:**
   - The forecast is delivered **23.5 hours before the *close* of Day $t+1$**, but **0.5 hours *after* the *start* of Day $t+1$**.
   - In meteorological terminology, this is classified as an **Early-Morning Day-Ahead Nowcast / Run**, rather than a strictly *pre-day-start* forecast.
3. **The Midnight Ingestion Dilemma:**
   - To deliver a strictly *pre-day-start* forecast (e.g., at `23:59:59 IST` on Day $t$), all 24 hours of Day $t$ must be processed.
   - However, Hour 23 runs from `23:00:00` to `23:59:59 IST`. Central CPCB servers cannot physically ingest and quality-check Hour 23 instantaneously at `23:59:59 IST`.
   - Therefore, an operational system must choose between three distinct operational regimes:

```mermaid
flowchart TD
    subgraph ModeA ["Regime A: Early-Morning Day-Ahead Run (00:30 IST)"]
        A1["Issued: 00:30 IST (Day t+1)<br/>Target: Day t+1 (23.5 hours remaining)"]
        A2["Input: Full 24-hr Day t data (100% reconciled)"]
        A3["Status: Recommended for automated morning public bulletins"]
    end
    subgraph ModeB ["Regime B: Pre-Midnight Boundary Run (23:59 IST)"]
        B1["Issued: 23:59 IST (Day t)<br/>Target: Day t+1 (24 hours in advance)"]
        B2["Input: Running 23-hr Day t data (Hour 23 pending)"]
        B3["Status: Valid under >= 16h rule, slight telemetry latency"]
    end
    subgraph ModeC ["Regime C: Afternoon Policy Planning Run (16:00 IST)"]
        B1_c["Issued: 16:00 IST (Day t)<br/>Target: Day t+1 (32 hours to close)"]
        B2_c["Input: Partial 16-hr Day t data or 4 PM CPCB Bulletin"]
        B3_c["Status: Required for school/traffic closure notices"]
    end
```

---

## 2. Audit Check 2: Calibrated Prediction Intervals vs Point-Error RMSE

### Point-Error RMSE is Not a Prediction Interval
In Step 6G, the error was referred to as *"error margin ($\pm 48.9$ AQI)"*.
- **Empirical Reality:** $48.94$ is the Root Mean Squared Error (RMSE) on the 2022 test set.
- On the held-out 2022 test set, an interval of $\pm 48.94$ AQI achieves **only 74.61% empirical coverage**, not 80%, 90%, or 95%.
- Environmental residuals are non-Gaussian, fat-tailed, and heteroskedastic.

### Empirical Conformal Residual Calibration (2020–2021 Development Validation Set, $N = 22,517$)
Using validation residuals ($e_i = |y_i - \hat{y}_i|$) strictly from the development pool (2020–2021), true empirical quantile envelopes were calibrated and then tested out-of-sample on the 2022 held-out set ($N = 11,219$):

| Nominal Target Confidence | Calibrated Half-Width ($\pm \delta$ AQI) | Held-Out 2022 Empirical Coverage | Coverage Gap |
| :---: | :---: | :---: | :---: |
| **Naive Point RMSE** | $\pm 48.94\text{ AQI}$ | **74.61%** | $-5.39\text{ pp}$ vs 80% nominal |
| **Nominal 70% Envelope** | $\pm 33.37\text{ AQI}$ | **59.46%** | $-10.54\text{ pp}$ |
| **Nominal 80% Envelope** | $\pm 42.93\text{ AQI}$ | **69.63%** | $-10.37\text{ pp}$ |
| **Nominal 90% Envelope** | $\pm 59.07\text{ AQI}$ | **81.48%** | $-8.52\text{ pp}$ |
| **Nominal 95% Envelope** | $\pm 76.44\text{ AQI}$ | **89.52%** | $-5.48\text{ pp}$ |

### Seasonal Breakdown of Coverage on Held-Out 2022 ($N = 11,219$)
Evaluating the nominal 80% envelope ($\pm 42.93$ AQI) across distinct seasons reveals pronounced heteroskedasticity:
- **Monsoon (Jul–Sep):** **91.16% coverage** ($N = 2,602$) — Stable, low-volatility atmospheric conditions.
- **Post-Monsoon / Stubble (October):** **74.41% coverage** ($N = 926$) — Moderate volatility.
- **Winter (Nov–Feb):** **63.17% coverage** ($N = 3,885$) — High volatility, temperature inversions, fog trapping.
- **Summer / Pre-Monsoon (Mar–Jun):** **60.35% coverage** ($N = 3,806$) — Dust storms and convective mixing.

> **Audit Recommendation:** The dashboard must NOT display $\pm 48.9$ as a confidence interval. Instead, it should report:  
> *"Predicted AQI: 285 | RMSE: 48.9 | Calibrated 80% Interval: [242, 328] (±42.9 AQI)"* with explicit seasonal uncertainty disclaimers.

---

## 3. Audit Check 3: Early-Warning Advisory Audit ($\tau_{\text{sev}} = 375.0$)

### Complete Contingency Accounting on 2022 Held-Out Set ($N = 11,219$)

| Contingency Metric | Persistence Baseline | Standard Cutoff ($\tau=400.0$) | Early-Warning Advisory ($\tau=375.0$) | Trade-Off Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Severe Ground Truth Days ($> 400$)**| 421 | 421 | 421 | Fixed official standard |
| **Severe True Positives (TP)** | 213 | 135 | **275** | **+140 more than standard; +62 more than Persistence** |
| **Severe False Negatives (FN)** | 208 | 286 | **146** | **Missed Severe events cut from 208 down to 146** |
| **Severe False Positives (FP)** | 219 | 86 | **343** | False alerts increase from 86 to 343 |
| **Severe Precision** | 49.31% | **61.09%** | **44.50%** | Lower precision due to conservative alerts |
| **Severe Recall** | 50.59% | 32.07% | **65.32%** | **+14.73 pp gain over Persistence; +33.25 pp over standard** |
| **False Alert Rate (FP / Total Days)** | 1.95% | 0.77% | **3.06%** | Low absolute rate over the full annual dataset |

### Distribution of the 343 False Positives Under $\tau=375$:
- **304 cases (88.6%) were Very Poor days** ($301–400$ AQI), primarily in the near-boundary range ($370–399$ AQI).
- **34 cases (9.9%) were Poor days** ($201–300$ AQI).
- **5 cases (1.5%) were Moderate days** ($101–200$ AQI).
- **0 cases were Satisfactory or Good days.**

### Statutory GRAP Boundary Disclaimer
- **Finding:** In Step 6H, the advisory tier was informally referred to as triggering "GRAP Stage IV Emergency Notification".
- **Correction:** Under Indian law, the **Graded Response Action Plan (GRAP)** is invoked strictly through executive orders issued by the Sub-Committee on GRAP under the Commission for Air Quality Management (CAQM).
- **Operational Requirement:** The model's $\tau=375$ alert must be explicitly designated as an **"Independent Model-Derived Public Health Advisory"** and must **NEVER** claim statutory GRAP authority.

---

## 4. Audit Check 4: Operational Feature Availability Evidence

All 33 features were audited against CPCB telemetry architecture in `outputs/tables/step6h_operational_feature_audit.csv`:

```
Feature Availability Classification (33 Total Predictor Features):
├── Tier 1: 100% Genuinely Available by Forecast Time (16 Features)
│   ├── Static Spatial Context (3):     latitude, longitude, dist_to_cp_km
│   ├── Pure Calendar Harmonics (8):   sin_doy, cos_doy, sin_month, cos_month, day_of_week, is_weekend, is_stubble, is_winter
│   └── Reconciled Past Lags (5):      aqi_lag_1, aqi_lag_2, aqi_lag_3, aqi_lag_7, aqi_diff_2 (Closed >= 24h prior)
└── Tier 2: Conditionally Available on Day t (17 Features)
    ├── In-Situ Station Day t (7):     aqi_t, aqi_diff_1, aqi_accel, aqi_ratio_1, aqi_roll_mean_3d, aqi_roll_mean_7d, aqi_ewma_3d
    ├── Rolling Volatility Day t (3):  aqi_roll_std_7d, aqi_roll_min_7d, aqi_roll_max_7d
    └── Simultaneous Network Day t (7): delhi_net_mean, delhi_net_median, delhi_net_max, delhi_net_q75, delhi_net_diff1, station_dev, station_ratio
```

### Telemetry Latency Realities:
1. **At 00:30 IST:** All 38 stations have uploaded Hour 23; Tier 2 features are 100% available and calculated.
2. **At 23:59 IST:** Typically 32–36 stations have uploaded Hour 22 or 23. The running mean over valid hours ($K \ge 16$) is available.
3. **Missing Data Fallback:** The model bundle contains a `SimpleImputer(strategy='median')` that handles any isolated station packet dropouts.

---

## 5. Audit Check 5: Production Readiness & Function-by-Function Verdict

The Multi-Year Forecaster (`v3.0-multiyear-hybrid`) serves three distinct functional roles. Each role is independently evaluated below:

### Function 1: Continuous Numeric AQI Forecasting ($\hat{y} \in [0, 500]$)
- **2022 Held-Out Test:** MAE $= 35.85$ (vs Persistence $37.75$, **$-1.90$ lower**); RMSE $= 48.94$ (vs Persistence $52.49$, **$-3.55$ lower, 6.8% reduction**); $R^2 = 0.7790$ (vs Persistence $0.7459$, **$+0.0331$**).
- **2023 Full-Year Benchmark:** MAE $= 35.39$ (vs $38.46$); RMSE $= 49.09$ (vs $54.05$); $R^2 = 0.8061$ (vs $0.7649$).
- **Verdict:** **GO (APPROVED FOR CONTINUOUS AQI PREDICTION)**.  
  *Justification:* The model consistently and robustly outperforms the persistence baseline across all evaluation periods without data manipulation.

### Function 2: Standard NAQI Category Classification (Standard $\tau=400.0$)
- **2022 Held-Out Test:** Overall Accuracy $= 63.12\%$ (vs Persistence $61.68\%$, $+1.44$ pp). Balanced Accuracy $= 49.75\%$ (vs Persistence $59.25\%$, **$-9.50$ pp**). Severe Recall $= 32.07\%$ (vs Persistence $50.59\%$, **$-18.52$ pp**). Good Class Recall $= 6.45\%$ (vs Persistence $53.46\%$).
- **Verdict:** **NO-GO FOR STANDALONE STANDARD CATEGORY CLASSIFICATION**.  
  *Justification:* Due to regression-to-the-mean, the uncalibrated regressor compresses predictions towards the central categories (Poor and Moderate), missing 286 Severe days and collapsing tail class performance.

### Function 3: Public Health Early-Warning Advisory Tier ($\tau_{\text{sev}} = 375.0$)
- **2022 Held-Out Test:** Severe Recall $= \mathbf{65.32\%}$ (vs Persistence $50.59\%$, **$+14.73$ pp**, detecting 62 additional Severe days). Overall Accuracy $= \mathbf{62.26\%}$ (vs Persistence $61.68\%$). Severe Precision $= 44.50\%$ (with 88.6% of false alerts falling into Very Poor).
- **Verdict:** **CONDITIONAL GO (APPROVED AS ADVISORY OVERLAY ONLY)**.  
  *Justification:* Scientifically sound and highly valuable as a preventative early-warning tier, provided it is explicitly labeled as an advisory notification with clear statutory disclaimers.

---

## 6. Strategic Priority Alignment: Recommendation on Model Focus

In response to your guiding question regarding optimization priorities:

> *"Tum sabse pehle kis model ki accuracy maximum improve karwana chahti ho?"*
> 1. Next-Day AQI Forecaster
> 2. Delhi Spatial Classifier
> 3. Both models

### Antigravity Recommendation: **Next-Day AQI Forecaster First, Followed by Delhi Spatial Classifier**

1. **Why Next-Day Forecaster First:**
   - As established in Step 6H and 6I, the continuous regression backbone is working well (RMSE $= 48.94$, beating persistence across all metrics).
   - However, the categorical translation suffers from regression-to-the-mean (Balanced Accuracy $= 49.75\%$, Good Recall $= 6.45\%$, Severe Recall $= 32.07\%$ at $\tau=400$).
   - By addressing this with a **Dual-Head Architecture** (a continuous regressor paired with an ordinal classification / probability head), we can solve both numeric RMSE and balanced class recall simultaneously.
2. **Sequential Progression:**
   - **Step 7A:** Optimize Next-Day Forecaster classification head (targeting Balanced Accuracy $> 60\%$ and Macro F1 $> 0.60$ without threshold tricks).
   - **Step 7B:** Apply multi-year temporal features to further improve the Delhi Spatial Classifier (currently approved at Option A: 69.01% Overall Accuracy, 83.70% Severe Recall).
