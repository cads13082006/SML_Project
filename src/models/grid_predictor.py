"""
grid_predictor.py - Production Grid Inference Service
======================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Supports real-time and batch spatial prediction across all 3,116 Delhi grid cells
for any calendar date in 2023 using promoted Option A (Threshold-Shifted ExtraTrees, 69.01% Acc)
and frozen CP4 baselines (Random Forest, HistGradientBoosting).

Strict Scientific Invariants:
1. Ground Truth Separation: Ground observations and model predictions are strictly distinguished.
2. Unmonitored Transparency: Cells without CPCB monitoring stations are explicitly flagged as UNMONITORED.
3. Zero Target Leakage: Models strictly receive only the 46 canonical environmental predictors.
"""

import json
import pathlib
import time
from typing import Dict, List, Optional, Any, Tuple
import joblib
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

from src.models.model_protocol import (
    load_canonical_features,
    AQI_CATEGORIES,
    INT_TO_CATEGORY,
    CATEGORY_TO_INT,
    ThresholdShiftedClassifier
)

GRID_INFERENCE_PARQUET = REPO_ROOT / "data" / "processed" / "train_ready" / "delhi_staml_full_grid_inference_2023.parquet"
GROUND_TARGETS_PARQUET = REPO_ROOT / "data" / "processed" / "ground_targets" / "ground_grid_targets_daily.parquet"
MASTER_GRID_GEOMETRY = REPO_ROOT / "data" / "processed" / "master_grid_geometry.parquet"
MODELS_DIR = REPO_ROOT / "outputs" / "models" / "artifacts"

# Cached model containers
_LOADED_MODELS = {}
_GRID_GEOMETRY = None
_GROUND_LOOKUP = None


def load_model(model_name: str = "optionA"):
    """Load and cache deployment model."""
    clean_name = model_name.lower().strip()
    if clean_name in _LOADED_MODELS:
        return _LOADED_MODELS[clean_name]
    
    if clean_name in ["optiona", "thresh_shift_et", "champion"]:
        path = MODELS_DIR / "optionA_thresh_shift_et_full_model.joblib"
    elif clean_name in ["rf", "random_forest"]:
        path = MODELS_DIR / "rf_full_model.joblib"
    elif clean_name in ["hgb", "hist_gradient_boosting"]:
        path = MODELS_DIR / "hgb_full_model.joblib"
    else:
        raise ValueError(f"Unknown model name: {model_name}. Supported: 'optionA', 'rf', 'hgb'")
        
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
        
    model = joblib.load(path)
    _LOADED_MODELS[clean_name] = model
    return model


def get_grid_metadata() -> pd.DataFrame:
    """Load grid geometry metadata (3,116 cells with coordinates)."""
    global _GRID_GEOMETRY
    if _GRID_GEOMETRY is None:
        if MASTER_GRID_GEOMETRY.exists():
            _GRID_GEOMETRY = pd.read_parquet(MASTER_GRID_GEOMETRY)
        else:
            # Fallback to inference parquet sample
            df_sample = pd.read_parquet(GRID_INFERENCE_PARQUET, columns=["cell_id", "centroid_lat", "centroid_lon", "sinu_x_m", "sinu_y_m"])
            _GRID_GEOMETRY = df_sample.drop_duplicates(subset=["cell_id"]).reset_index(drop=True)
    return _GRID_GEOMETRY


def get_ground_observations_lookup() -> pd.DataFrame:
    """Load ground observations for collocation matching."""
    global _GROUND_LOOKUP
    if _GROUND_LOOKUP is None:
        if GROUND_TARGETS_PARQUET.exists():
            _GROUND_LOOKUP = pd.read_parquet(GROUND_TARGETS_PARQUET)
        else:
            _GROUND_LOOKUP = pd.DataFrame()
    return _GROUND_LOOKUP


def predict_cell_day(
    cell_id: str,
    date: str,
    model_choice: str = "optionA"
) -> Dict[str, Any]:
    """
    Generate authentic single cell-day prediction.
    
    Returns structured dictionary with:
    - Predicted category and 6-class probabilities.
    - Model metadata (version, accuracy).
    - Ground observation comparison (if collocated with a ground monitor).
    - Environmental predictor telemetry.
    """
    t0 = time.time()
    features = load_canonical_features(REPO_ROOT)
    
    # 1. Fetch cell-day row with PyArrow pushdown filter
    cols_to_load = list(dict.fromkeys(["cell_id", "date"] + features))
    df_cell = pd.read_parquet(
        GRID_INFERENCE_PARQUET,
        columns=cols_to_load,
        filters=[[("cell_id", "==", cell_id), ("date", "==", date)]]
    )
    
    if len(df_cell) == 0:
        raise ValueError(f"No grid data found for cell '{cell_id}' on date '{date}'. (Valid 2023 dates only)")
        
    row = df_cell.iloc[0]
    X_input = df_cell[features]
    
    # 2. Run inference with requested model
    model = load_model(model_choice)
    
    clean_choice = model_choice.lower().strip()
    if clean_choice in ["optiona", "thresh_shift_et", "champion"]:
        pred_code = int(model.predict(X_input)[0])
        pred_cat = INT_TO_CATEGORY[pred_code]
        probs = model.predict_proba(X_input)[0]
        model_meta = {
            "name": "Option A: Threshold-Shifted ExtraTrees",
            "version": "v2.0-optionA-acc69.01",
            "validated_accuracy": "69.01%",
            "severe_recall": "83.70%",
            "decision_threshold_severe": 0.30,
            "status": "Production Champion"
        }
    elif clean_choice in ["rf", "random_forest"]:
        pred_code = int(model.predict(X_input)[0])
        pred_cat = INT_TO_CATEGORY[pred_code]
        probs = model.predict_proba(X_input)[0]
        model_meta = {
            "name": "Random Forest (CP4 Baseline)",
            "version": "v1.0-cp4-rf",
            "validated_accuracy": "65.47%",
            "severe_recall": "78.50%",
            "status": "Preserved Baseline"
        }
    elif clean_choice in ["hgb", "hist_gradient_boosting"]:
        pred_code = int(model.predict(X_input)[0])
        pred_cat = INT_TO_CATEGORY[pred_code]
        probs = model.predict_proba(X_input)[0]
        model_meta = {
            "name": "HistGradientBoosting (CP4 Baseline)",
            "version": "v1.0-cp4-hgb",
            "validated_accuracy": "65.33%",
            "severe_recall": "78.38%",
            "status": "Preserved Baseline"
        }
        
    prob_dict = {AQI_CATEGORIES[i]: float(probs[i]) for i in range(len(AQI_CATEGORIES))}
    
    # 3. Check ground observation collocation
    ground_df = get_ground_observations_lookup()
    ground_obs = None
    is_monitored = False
    
    if len(ground_df) > 0 and "cell_id" in ground_df.columns and "date" in ground_df.columns:
        match = ground_df[(ground_df["cell_id"] == cell_id) & (ground_df["date"] == date)]
        if len(match) > 0:
            m_row = match.iloc[0]
            is_monitored = True
            ground_obs = {
                "observed_category": str(m_row.get("target_aqi_overpass_category", m_row.get("naqi_category", "Unknown"))),
                "observed_aqi_numeric": float(m_row.get("target_aqi_overpass", m_row.get("aqi_overpass_mean", np.nan))),
                "station_id": str(m_row.get("station_id", "CPCB Station")),
                "station_name": str(m_row.get("station_name", "CPCB Ground Monitor")),
                "verification_status": "AUTHENTIC CPCB/DPCC GROUND OBSERVATION"
            }
            
    # 4. Feature availability & environmental telemetry
    telemetry = {
        "modis_aod_550": float(row.get("modis_mean_aod_055", np.nan)),
        "s5p_no2_mol_m2": float(row.get("s5p_area_weighted_no2_mol_m2", np.nan)),
        "merra2_pblh_m": float(row.get("merra2_pblh_overpass", np.nan)),
        "merra2_ventilation_index_m2_s": float(row.get("merra2_ventilation_index", np.nan)),
        "merra2_t2m_celsius": float(row.get("merra2_t2m_overpass", np.nan) - 273.15) if pd.notnull(row.get("merra2_t2m_overpass")) else np.nan,
        "merra2_wind_speed_m_s": float(row.get("merra2_wind_speed_overpass", np.nan)),
        "is_modis_observed": bool(row.get("is_observed_modis", False)),
        "is_s5p_observed": bool(row.get("is_observed_s5p", False))
    }
    
    elapsed = time.time() - t0
    
    return {
        "cell_id": cell_id,
        "date": date,
        "coordinates": {
            "latitude": float(row["centroid_lat"]),
            "longitude": float(row["centroid_lon"])
        },
        "model": model_meta,
        "prediction": {
            "predicted_category": pred_cat,
            "predicted_code": pred_code,
            "probabilities": prob_dict,
            "confidence_score": float(np.max(probs))
        },
        "ground_observation": ground_obs,
        "is_monitored_cell": is_monitored,
        "environmental_telemetry": telemetry,
        "inference_time_ms": round(elapsed * 1000, 2)
    }
