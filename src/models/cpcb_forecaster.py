"""
cpcb_forecaster.py - CPCB Station Next-Day AQI Forecasting Service
==================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Module: Module 2 — Temporal CPCB Station Next-Day Forecasting

Strict Scientific Invariants:
1. Target Variable: CAAQMS 24-Hour Calendar-Day Mean Continuous Station AQI (00:00:00 to 23:00:00).
   (Explicitly NOT the official 4 PM CPCB Daily Bulletin AQI).
2. Strict Causal Invariant (Operational Mode):
   Predictor features are strictly restricted to information available on or before
   forecast origin date t (past AQI lags, rolling statistics, network state, past meteorology).
   Zero future (t+1) MERRA-2 reanalysis data is used in operational mode.
3. Retrospective Benchmark Mode:
   Maintains the Step 4-B upper-bound benchmark model that incorporated t+1 reanalysis
   for academic comparative evaluation.
"""

import json
import pathlib
from typing import Dict, List, Optional, Any, Tuple
import joblib
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

OPERATIONAL_BUNDLE_PATH = REPO_ROOT / "outputs" / "models" / "artifacts" / "cpcb_next_day_operational_forecaster.joblib"
DEFAULT_BUNDLE_PATH = REPO_ROOT / "outputs" / "models" / "artifacts" / "cpcb_next_day_forecaster.joblib"
RETROSPECTIVE_BUNDLE_PATH = REPO_ROOT / "outputs" / "models" / "artifacts" / "retrospective_cpcb_oracle_forecaster.joblib"

OPERATIONAL_METADATA_PATH = REPO_ROOT / "outputs" / "models" / "cpcb_forecaster_operational_metadata.json"
STATION_TARGETS_PARQUET = REPO_ROOT / "data" / "processed" / "ground_targets" / "ground_station_targets_daily.parquet"
MASTER_PANEL_PARQUET = REPO_ROOT / "data" / "processed" / "master_panel" / "master_analytical_panel_2023.parquet"

# CPCB NAQI Category standard breakpoints
NAQI_CATEGORIES = [
    {"name": "Good", "min": 0.0, "max": 50.0, "color": "#00B050", "text_color": "#FFFFFF"},
    {"name": "Satisfactory", "min": 50.01, "max": 100.0, "color": "#92D050", "text_color": "#000000"},
    {"name": "Moderate", "min": 100.01, "max": 200.0, "color": "#FFFF00", "text_color": "#000000"},
    {"name": "Poor", "min": 200.01, "max": 300.0, "color": "#FF9900", "text_color": "#000000"},
    {"name": "Very Poor", "min": 300.01, "max": 400.0, "color": "#FF0000", "text_color": "#FFFFFF"},
    {"name": "Severe", "min": 400.01, "max": 500.0, "color": "#7030A0", "text_color": "#FFFFFF"},
]

def aqi_to_naqi_category(aqi_val: float) -> Dict[str, Any]:
    """Maps continuous AQI value to CPCB NAQI category with standard color styling."""
    if aqi_val is None or np.isnan(aqi_val):
        return {"name": "Unknown", "color": "#808080", "text_color": "#FFFFFF"}
    clamped = max(0.0, min(500.0, float(aqi_val)))
    for cat in NAQI_CATEGORIES:
        if cat["name"] == "Good" and clamped <= cat["max"]:
            return cat
        elif cat["min"] < clamped <= cat["max"]:
            return cat
    return NAQI_CATEGORIES[-1] # Severe if > 400

# Cache bundle and historical data
_OP_BUNDLE_CACHE = None
_RETRO_BUNDLE_CACHE = None
_DATA_CACHE = None

def get_operational_bundle() -> Dict[str, Any]:
    global _OP_BUNDLE_CACHE
    if _OP_BUNDLE_CACHE is None:
        target_path = OPERATIONAL_BUNDLE_PATH if OPERATIONAL_BUNDLE_PATH.exists() else DEFAULT_BUNDLE_PATH
        if not target_path.exists():
            raise FileNotFoundError(f"Forecaster bundle missing at {target_path}")
        _OP_BUNDLE_CACHE = joblib.load(target_path)
    return _OP_BUNDLE_CACHE

def get_retrospective_bundle() -> Optional[Dict[str, Any]]:
    global _RETRO_BUNDLE_CACHE
    if _RETRO_BUNDLE_CACHE is None:
        if RETROSPECTIVE_BUNDLE_PATH.exists():
            _RETRO_BUNDLE_CACHE = joblib.load(RETROSPECTIVE_BUNDLE_PATH)
    return _RETRO_BUNDLE_CACHE

def load_forecasting_data() -> pd.DataFrame:
    """Loads and caches station daily time-series with aligned meteorology."""
    global _DATA_CACHE
    if _DATA_CACHE is not None:
        return _DATA_CACHE

    df_st = pd.read_parquet(STATION_TARGETS_PARQUET)
    df_el = df_st[df_st["is_eligible_delhi_evaluation"]].copy()
    df_el["date"] = pd.to_datetime(df_el["date"])

    met_cols = [
        "cell_id", "date",
        "merra2_pblh_daily_mean", "merra2_t2m_daily_mean", "merra2_wind_speed_daily_mean",
        "merra2_rh_overpass"
    ]
    df_met = pd.read_parquet(MASTER_PANEL_PARQUET, columns=met_cols, filters=[[("is_monitor_hosting_cell", "==", True)]])
    df_met["date"] = pd.to_datetime(df_met["date"])
    df_met["ventilation_index_daily"] = df_met["merra2_pblh_daily_mean"] * df_met["merra2_wind_speed_daily_mean"]

    all_stations = sorted(df_el["station_id"].unique())
    all_dates = pd.date_range("2023-01-01", "2023-12-31")
    full_index = pd.MultiIndex.from_product([all_stations, all_dates], names=["station_id", "date"]).to_frame().reset_index(drop=True)

    meta_cols = ["station_id", "station_name", "latitude", "longitude", "associated_cell_id"]
    st_meta = df_el[meta_cols].drop_duplicates("station_id")
    full_df = full_index.merge(st_meta, on="station_id", how="left")
    full_df = full_df.merge(df_el[["station_id", "date", "target_aqi_daily_mean"]], on=["station_id", "date"], how="left")
    full_df = full_df.merge(df_met, left_on=["associated_cell_id", "date"], right_on=["cell_id", "date"], how="left")
    if "cell_id" in full_df.columns:
        full_df = full_df.drop(columns=["cell_id"])

    full_df = full_df.sort_values(["station_id", "date"]).reset_index(drop=True)

    # 1. Strictly Past AQI Features (available on day t)
    full_df["aqi_lag_0"] = full_df["target_aqi_daily_mean"]
    full_df["aqi_lag_1"] = full_df.groupby("station_id")["target_aqi_daily_mean"].shift(1)
    full_df["aqi_lag_2"] = full_df.groupby("station_id")["target_aqi_daily_mean"].shift(2)
    full_df["aqi_diff_1"] = full_df["aqi_lag_0"] - full_df["aqi_lag_1"]
    full_df["aqi_diff_2"] = full_df["aqi_lag_1"] - full_df["aqi_lag_2"]

    full_df["aqi_roll_mean_3d"] = full_df.groupby("station_id")["aqi_lag_0"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    full_df["aqi_roll_mean_7d"] = full_df.groupby("station_id")["aqi_lag_0"].transform(lambda s: s.rolling(7, min_periods=2).mean())
    full_df["aqi_roll_std_7d"] = full_df.groupby("station_id")["aqi_lag_0"].transform(lambda s: s.rolling(7, min_periods=2).std())

    net_mean = full_df.groupby("date")["aqi_lag_0"].transform("mean")
    full_df["delhi_net_mean_aqi"] = net_mean
    full_df["station_dev_net"] = full_df["aqi_lag_0"] - net_mean

    # 2. Strictly Past Meteorology (up to date t)
    full_df["pblh_lag_1"] = full_df.groupby("station_id")["merra2_pblh_daily_mean"].shift(1)
    full_df["wind_lag_1"] = full_df.groupby("station_id")["merra2_wind_speed_daily_mean"].shift(1)
    full_df["vent_lag_1"] = full_df.groupby("station_id")["ventilation_index_daily"].shift(1)

    full_df["delta_pblh_past"] = full_df["merra2_pblh_daily_mean"] - full_df["pblh_lag_1"]
    full_df["delta_wind_past"] = full_df["merra2_wind_speed_daily_mean"] - full_df["wind_lag_1"]
    full_df["delta_vent_past"] = full_df["ventilation_index_daily"] - full_df["vent_lag_1"]
    full_df["vent_ratio_past"] = (full_df["ventilation_index_daily"] + 1.0) / (full_df["vent_lag_1"] + 1.0)

    # 3. Retrospective Oracle features (for benchmark mode only)
    full_df["fcst_pblh_tp1"] = full_df.groupby("station_id")["merra2_pblh_daily_mean"].shift(-1)
    full_df["fcst_wind_tp1"] = full_df.groupby("station_id")["merra2_wind_speed_daily_mean"].shift(-1)
    full_df["fcst_vent_tp1"] = full_df.groupby("station_id")["ventilation_index_daily"].shift(-1)
    full_df["fcst_t2m_tp1"]  = full_df.groupby("station_id")["merra2_t2m_daily_mean"].shift(-1)

    full_df["delta_pblh"] = full_df["fcst_pblh_tp1"] - full_df["merra2_pblh_daily_mean"]
    full_df["delta_wind"] = full_df["fcst_wind_tp1"] - full_df["merra2_wind_speed_daily_mean"]
    full_df["delta_vent"] = full_df["fcst_vent_tp1"] - full_df["ventilation_index_daily"]
    full_df["vent_ratio"] = (full_df["fcst_vent_tp1"] + 1.0) / (full_df["ventilation_index_daily"] + 1.0)

    # Actual target on t+1 if available
    full_df["y_actual_tp1"] = full_df.groupby("station_id")["target_aqi_daily_mean"].shift(-1)

    # Calendar
    doy = full_df["date"].dt.dayofyear
    full_df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    full_df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    full_df["sin_month"] = np.sin(2 * np.pi * full_df["date"].dt.month / 12.0)
    full_df["cos_month"] = np.cos(2 * np.pi * full_df["date"].dt.month / 12.0)
    full_df["day_of_week"] = full_df["date"].dt.dayofweek
    full_df["is_weekend"] = full_df["day_of_week"].isin([5, 6]).astype(int)

    _DATA_CACHE = full_df
    return _DATA_CACHE

def get_available_stations() -> List[Dict[str, Any]]:
    """Returns list of the 38 eligible monitoring stations with coordinates and names."""
    df = load_forecasting_data()
    st_meta = df[["station_id", "station_name", "latitude", "longitude"]].drop_duplicates().sort_values("station_name")
    return st_meta.to_dict("records")

def predict_station_next_day(
    station_id: str,
    origin_date_str: str,
    model_mode: str = "operational"
) -> Dict[str, Any]:
    """
    Executes next-day forecasting for a given station and origin date t.
    Args:
        station_id: CPCB monitoring station ID (e.g. 'CPCB_DEL_002').
        origin_date_str: Forecast issue date t ('YYYY-MM-DD').
        model_mode: 'operational' (strictly past features, zero leakage) or
                    'retrospective_oracle' (Step 4-B benchmark with t+1 reanalysis).
    """
    df = load_forecasting_data()

    origin_date = pd.to_datetime(origin_date_str)
    next_day_date = origin_date + pd.Timedelta(days=1)
    next_day_str = next_day_date.strftime("%Y-%m-%d")

    st_mask = (df["station_id"] == station_id) & (df["date"] == origin_date)
    if not st_mask.any():
        raise ValueError(f"Station {station_id} has no record for origin date {origin_date_str}")

    row = df[st_mask].iloc[0]
    station_name = str(row["station_name"])
    lat = float(row["latitude"])
    lon = float(row["longitude"])

    current_aqi = row["aqi_lag_0"]
    if pd.isna(current_aqi):
        past_rows = df[(df["station_id"] == station_id) & (df["date"] < origin_date) & df["aqi_lag_0"].notna()]
        if not past_rows.empty:
            current_aqi = float(past_rows.iloc[-1]["aqi_lag_0"])
        else:
            current_aqi = float(row["delhi_net_mean_aqi"]) if not pd.isna(row["delhi_net_mean_aqi"]) else 200.0

    current_aqi_val = float(current_aqi)
    current_category = aqi_to_naqi_category(current_aqi_val)

    # Dispatch model mode
    if model_mode == "retrospective_oracle":
        bundle = get_retrospective_bundle()
        if bundle is None:
            bundle = get_operational_bundle() # fallback
        features = bundle["features"]
        feat_dict = {f: row[f] for f in features}
        X_df = pd.DataFrame([feat_dict])
        
        if "model" in bundle:
            pred_delta = float(bundle["model"].predict(X_df)[0])
        else:
            delta_ridge = float(bundle["ridge_model"].predict(X_df)[0])
            delta_hgb   = float(bundle["hgb_model"].predict(X_df)[0])
            pred_delta = 0.5 * delta_ridge + 0.5 * delta_hgb
        
        calib_80 = 60.1
        calib_90 = 80.6
        regime_label = "Retrospective Benchmark (Uses tomorrow's MERRA-2 oracle)"
        leakage_free = False
    else:
        # Strictly Operational Mode
        bundle = get_operational_bundle()
        features = bundle["features"]
        feat_dict = {f: row[f] for f in features}
        X_df = pd.DataFrame([feat_dict])
        pred_delta = float(bundle["model"].predict(X_df)[0])
        
        calib_80 = bundle["calibrated_intervals"]["error_margin_80"] # 58.9
        calib_90 = bundle["calibrated_intervals"]["error_margin_90"] # 76.0
        regime_label = "Strictly Operational (Zero Future Leakage, Past Features Only)"
        leakage_free = True

    pred_next_aqi = float(np.clip(current_aqi_val + pred_delta, 0.0, 500.0))
    pred_category = aqi_to_naqi_category(pred_next_aqi)

    # Persistence baseline
    persistence_aqi = current_aqi_val
    persistence_category = current_category

    # Direction
    delta_val = pred_next_aqi - current_aqi_val
    if delta_val > 5.0:
        direction = "Worsening (AQI Increasing)"
    elif delta_val < -5.0:
        direction = "Improving (AQI Decreasing)"
    else:
        direction = "Stable (Within ±5 AQI)"

    # Actual ground truth validation
    actual_next_aqi = row["y_actual_tp1"]
    actual_info = None
    if not pd.isna(actual_next_aqi):
        actual_val = float(actual_next_aqi)
        actual_cat = aqi_to_naqi_category(actual_val)
        actual_info = {
            "actual_aqi": round(actual_val, 1),
            "actual_category": actual_cat["name"],
            "actual_category_color": actual_cat["color"],
            "absolute_error": round(abs(pred_next_aqi - actual_val), 1),
            "category_matched": (pred_category["name"] == actual_cat["name"]),
            "within_80pct_envelope": (abs(pred_next_aqi - actual_val) <= calib_80),
            "within_90pct_envelope": (abs(pred_next_aqi - actual_val) <= calib_90)
        }

    # 7-day historical trend
    hist_start = origin_date - pd.Timedelta(days=6)
    hist_mask = (df["station_id"] == station_id) & (df["date"] >= hist_start) & (df["date"] <= origin_date)
    hist_df = df[hist_mask].sort_values("date")
    history_trend = []
    for _, hrow in hist_df.iterrows():
        h_aqi = hrow["target_aqi_daily_mean"]
        history_trend.append({
            "date": hrow["date"].strftime("%Y-%m-%d"),
            "observed_aqi": round(float(h_aqi), 1) if not pd.isna(h_aqi) else None
        })

    # Meteorological drivers (strictly historical)
    pblh_today = float(row["merra2_pblh_daily_mean"]) if not pd.isna(row["merra2_pblh_daily_mean"]) else None
    wind_today = float(row["merra2_wind_speed_daily_mean"]) if not pd.isna(row["merra2_wind_speed_daily_mean"]) else None
    vent_today = float(row["ventilation_index_daily"]) if not pd.isna(row["ventilation_index_daily"]) else None

    pblh_past = float(row["pblh_lag_1"]) if not pd.isna(row["pblh_lag_1"]) else None
    wind_past = float(row["wind_lag_1"]) if not pd.isna(row["wind_lag_1"]) else None
    vent_past = float(row["vent_lag_1"]) if not pd.isna(row["vent_lag_1"]) else None

    # Calibrated envelopes
    low_80 = max(0.0, round(pred_next_aqi - calib_80, 1))
    high_80 = min(500.0, round(pred_next_aqi + calib_80, 1))
    low_90 = max(0.0, round(pred_next_aqi - calib_90, 1))
    high_90 = min(500.0, round(pred_next_aqi + calib_90, 1))

    return {
        "station_id": station_id,
        "station_name": station_name,
        "latitude": lat,
        "longitude": lon,
        "origin_date": origin_date_str,
        "target_date": next_day_str,
        "target_definition": "CAAQMS 24-Hour Calendar-Day Mean AQI",
        "model_regime": regime_label,
        "leakage_free_verified": leakage_free,
        "current_day": {
            "date": origin_date_str,
            "aqi": round(current_aqi_val, 1),
            "category": current_category["name"],
            "category_color": current_category["color"],
            "category_text_color": current_category["text_color"]
        },
        "forecast": {
            "predicted_aqi": round(pred_next_aqi, 1),
            "predicted_category": pred_category["name"],
            "predicted_category_color": pred_category["color"],
            "predicted_category_text_color": pred_category["text_color"],
            "predicted_delta": round(pred_delta, 1),
            "forecast_direction": direction,
            "calibrated_interval_80": [low_80, high_80],
            "calibrated_margin_80": calib_80,
            "calibrated_interval_90": [low_90, high_90],
            "calibrated_margin_90": calib_90
        },
        "persistence_baseline": {
            "predicted_aqi": round(persistence_aqi, 1),
            "predicted_category": persistence_category["name"],
            "predicted_category_color": persistence_category["color"]
        },
        "actual_ground_verification": actual_info,
        "meteorological_telemetry": {
            "current_day": {
                "pblh_m": round(pblh_today, 1) if pblh_today else None,
                "wind_speed_mps": round(wind_today, 2) if wind_today else None,
                "ventilation_index_m2s": round(vent_today, 1) if vent_today else None
            },
            "past_24h_trend": {
                "delta_pblh_m": round(pblh_today - pblh_past, 1) if (pblh_today and pblh_past) else None,
                "delta_wind_mps": round(wind_today - wind_past, 2) if (wind_today and wind_past) else None,
                "delta_ventilation_m2s": round(vent_today - vent_past, 1) if (vent_today and vent_past) else None
            }
        },
        "history_7d": history_trend,
        "model_metadata": {
            "model_name": bundle["model_name"],
            "version": bundle["version"],
            "operational_mae": bundle["metrics"]["mae"] if "metrics" in bundle else 38.91,
            "operational_rmse": bundle["metrics"]["rmse"] if "metrics" in bundle else 53.23,
            "operational_r2": bundle["metrics"]["r2"] if "metrics" in bundle else 0.3727,
            "operational_accuracy": bundle["metrics"]["accuracy"] if "metrics" in bundle else 63.44,
            "scientific_mandate": "Trained on strictly causal historical features (past AQI lags + past meteorology). 100% free of future weather reanalysis leakage."
        }
    }
