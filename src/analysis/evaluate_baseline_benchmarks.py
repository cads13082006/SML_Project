"""
Non-ML Baseline Benchmarking for Spatial & Temporal Evaluation Protocols.
Milestone: Checkpoint 3-F (CP3-F)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Evaluates non-ML baselines:
1. IDW Spatial Baseline (Inverse Distance Weighting, p=2, metric Sinusoidal coords).
2. Temporal Persistence Baseline (AQI(s, t) = AQI(s, t-1)).
3. Climatological Baselines (Train Fold Global Mean, Monthly Mean, Seasonal Mean).

Across 4 Evaluation Protocols:
- Protocol A: Station-Grouped 5-Fold Cross-Validation.
- Protocol B: Contiguous Geographic Spatial Block Evaluation (5 zones).
- Protocol C: Buffered Spatial Block Holdouts (5.0 km and 10.0 km exclusion buffers).
- Protocol D: Temporal Out-of-Time Seasonal Holdouts (4 seasons).

Metrics computed:
- Regression: MAE, RMSE, R2, Bias, MedAE, MAPE (%).
- Classification (6 NAQI Categories): Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Confusion Matrix.

Outputs:
- outputs/metrics/baseline_benchmark_metrics.json
- outputs/metrics/baseline_fold_metrics.parquet
- outputs/metrics/evaluation_class_distribution.parquet
- data/processed/evaluation/baseline_predictions.parquet
"""

import os
import sys
import json
import logging
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import PROCESSED_DATA_DIR, OUTPUTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3F_BaselineBenchmark")

EVAL_DIR = PROCESSED_DATA_DIR / "evaluation"
METRICS_DIR = OUTPUTS_DIR / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

NAQI_CLASSES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def classify_naqi_category(aqi_val: float) -> str:
    """Classifies continuous AQI into official Indian NAQI categories."""
    if pd.isna(aqi_val) or aqi_val < 0:
        return "Unknown"
    if aqi_val <= 50.0:
        return "Good"
    elif aqi_val <= 100.0:
        return "Satisfactory"
    elif aqi_val <= 200.0:
        return "Moderate"
    elif aqi_val <= 300.0:
        return "Poor"
    elif aqi_val <= 400.0:
        return "Very Poor"
    else:
        return "Severe"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes comprehensive regression and 6-class NAQI classification metrics."""
    valid_mask = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {
            "n_samples": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "bias": None,
            "medae": None,
            "mape_pct": None,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "confusion_matrix": None
        }

    yt = y_true[valid_mask]
    yp = y_pred[valid_mask]

    err = yp - yt
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    bias = float(np.mean(err))
    medae = float(median_absolute_error(yt, yp))
    
    # R2 handling
    ss_tot = np.sum((yt - np.mean(yt))**2)
    if ss_tot > 1e-6:
        r2 = float(r2_score(yt, yp))
    else:
        r2 = 0.0
        
    mape = float(np.mean(np.abs(err / np.maximum(yt, 1.0))) * 100.0)

    # Classification metrics
    cat_true = [classify_naqi_category(v) for v in yt]
    cat_pred = [classify_naqi_category(v) for v in yp]

    acc = float(accuracy_score(cat_true, cat_pred))
    bal_acc = float(balanced_accuracy_score(cat_true, cat_pred))
    macro_f1 = float(f1_score(cat_true, cat_pred, labels=NAQI_CLASSES, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(cat_true, cat_pred, labels=NAQI_CLASSES, average="weighted", zero_division=0))
    cm = confusion_matrix(cat_true, cat_pred, labels=NAQI_CLASSES).tolist()

    return {
        "n_samples": n_valid,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "bias": round(bias, 2),
        "medae": round(medae, 2),
        "mape_pct": round(mape, 2),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm
    }


def compute_idw_prediction(
    test_coords: np.ndarray,
    train_coords: np.ndarray,
    train_values: np.ndarray,
    power: float = 2.0,
    fallback_value: float = 200.0
) -> np.ndarray:
    """
    Computes IDW interpolation predictions for test stations using train stations.
    Coordinates must be in projected metric Sinusoidal meters.
    """
    n_test = len(test_coords)
    n_train = len(train_coords)
    
    if n_train == 0:
        return np.full(n_test, fallback_value)

    # Vectorized pairwise Euclidean distance in meters: shape (n_test, n_train)
    dx = test_coords[:, 0:1] - train_coords[:, 0]
    dy = test_coords[:, 1:2] - train_coords[:, 1]
    dist = np.sqrt(dx**2 + dy**2)

    # Check for exact collocations (distance < 1m)
    zero_mask = dist < 1.0
    preds = np.zeros(n_test, dtype=float)

    # Non-zero weights
    # To prevent division by zero in reciprocal
    safe_dist = np.maximum(dist, 1.0)
    weights = 1.0 / (safe_dist ** power)
    sum_weights = np.sum(weights, axis=1)

    # Normal IDW calculation
    normal_preds = np.sum(weights * train_values, axis=1) / sum_weights
    preds[:] = normal_preds

    # Handle exact zero distance cases (if any collocated station in train)
    has_zeros = zero_mask.any(axis=1)
    if np.any(has_zeros):
        for idx in np.where(has_zeros)[0]:
            zero_cols = np.where(zero_mask[idx])[0]
            preds[idx] = np.mean(train_values[zero_cols])

    return preds


def run_baseline_benchmarking():
    start_time = time.time()
    logger.info("Starting CP3-F Non-ML Baseline Benchmarking...")

    # Load splits and manifests
    df_manifest = pd.read_parquet(EVAL_DIR / "evaluation_population_manifest.parquet")
    df_stn_splits = pd.read_parquet(EVAL_DIR / "station_grouped_splits.parquet")
    df_block_splits = pd.read_parquet(EVAL_DIR / "spatial_block_splits.parquet")
    df_buf_splits = pd.read_parquet(EVAL_DIR / "buffered_holdout_splits.parquet")
    df_temp_splits = pd.read_parquet(EVAL_DIR / "temporal_holdout_splits.parquet")

    logger.info(f"Loaded evaluation population: {len(df_manifest):,} valid Delhi station-days")

    # Add date datetime column and month/season for climatology
    df_manifest["dt"] = pd.to_datetime(df_manifest["date"])
    df_manifest["month"] = df_manifest["dt"].dt.month
    df_manifest["prev_dt"] = df_manifest["dt"] - pd.Timedelta(days=1)

    # Persistence lookup: (station_id, dt) -> target_aqi_overpass
    persistence_lookup = df_manifest.set_index(["station_id", "dt"])["target_aqi_overpass"].to_dict()

    # Load coordinates lookup from ground stations metadata
    df_meta = pd.read_parquet(PROCESSED_DATA_DIR / "ground_targets" / "ground_stations_metadata.parquet")
    stn_coords = df_meta.set_index("station_id")[["sin_x", "sin_y"]].to_dict(orient="index")

    # Store all test fold predictions for detailed reporting & validation
    all_pred_records = []
    fold_metric_records = []

    # =========================================================================
    # PROTOCOL A: STATION-GROUPED 5-FOLD CV
    # =========================================================================
    logger.info("--- Evaluating Protocol A: Station-Grouped 5-Fold CV ---")
    df_stn_splits["dt"] = pd.to_datetime(df_stn_splits["date"])
    df_stn_splits["month"] = df_stn_splits["dt"].dt.month

    for fold in range(5):
        test_df = df_stn_splits[df_stn_splits["fold"] == fold].copy().reset_index(drop=True)
        train_df = df_stn_splits[df_stn_splits["fold"] != fold].copy().reset_index(drop=True)

        # 1. Climatological baselines from train fold ONLY
        global_mean = float(train_df["target_aqi_overpass"].mean())
        monthly_means = train_df.groupby("month")["target_aqi_overpass"].mean().to_dict()

        test_y = test_df["target_aqi_overpass"].values
        test_dates = test_df["date"].values
        test_sids = test_df["station_id"].values

        # Predictions arrays
        pred_idw = np.zeros(len(test_df), dtype=float)
        pred_pers = np.full(len(test_df), np.nan, dtype=float)
        pred_clim_global = np.full(len(test_df), global_mean, dtype=float)
        pred_clim_monthly = test_df["month"].map(lambda m: monthly_means.get(m, global_mean)).values

        # Date-by-date IDW and persistence
        train_by_date = {dt: grp for dt, grp in train_df.groupby("date")}

        for dt_val, group in test_df.groupby("date"):
            test_indices = group.index.values
            t_coords = group[["sin_x", "sin_y"]].values

            if dt_val in train_by_date:
                tr_group = train_by_date[dt_val]
                tr_coords = tr_group[["sin_x", "sin_y"]].values
                tr_vals = tr_group["target_aqi_overpass"].values
                p_idw = compute_idw_prediction(t_coords, tr_coords, tr_vals, power=2.0, fallback_value=global_mean)
            else:
                p_idw = np.full(len(group), global_mean)

            pred_idw[test_indices] = p_idw

        # Persistence
        for i, (sid, dt_val) in enumerate(zip(test_sids, test_df["dt"])):
            prev_d = dt_val - pd.Timedelta(days=1)
            if (sid, prev_d) in persistence_lookup:
                pred_pers[i] = persistence_lookup[(sid, prev_d)]

        # Record predictions
        for i, (idx, row) in enumerate(test_df.iterrows()):
            all_pred_records.append({
                "protocol": "Protocol_A_Station_Grouped_5Fold",
                "split_name": f"Fold_{fold}",
                "fold_id": str(fold),
                "station_id": row["station_id"],
                "date": row["date"],
                "y_true": float(test_y[i]),
                "pred_idw": float(pred_idw[i]),
                "pred_persistence": float(pred_pers[i]) if not np.isnan(pred_pers[i]) else None,
                "pred_clim_global": float(pred_clim_global[i]),
                "pred_clim_monthly": float(pred_clim_monthly[i])
            })

        # Compute metrics for this fold
        m_idw = compute_metrics(test_y, pred_idw)
        m_pers = compute_metrics(test_y, pred_pers)
        m_clim_g = compute_metrics(test_y, pred_clim_global)
        m_clim_m = compute_metrics(test_y, pred_clim_monthly)

        for b_name, m_dict in [
            ("IDW_Spatial", m_idw),
            ("Temporal_Persistence", m_pers),
            ("Climatology_Global", m_clim_g),
            ("Climatology_Monthly", m_clim_m)
        ]:
            rec = {
                "protocol": "Protocol_A_Station_Grouped_5Fold",
                "split_name": f"Fold_{fold}",
                "fold_id": str(fold),
                "baseline_name": b_name,
                **m_dict
            }
            del rec["confusion_matrix"]
            fold_metric_records.append(rec)

        logger.info(f"Fold {fold} ({len(test_df):,} samples) | IDW MAE: {m_idw['mae']} | Pers MAE: {m_pers['mae']} | Monthly Clim MAE: {m_clim_m['mae']}")

    # =========================================================================
    # PROTOCOL B: CONTIGUOUS SPATIAL BLOCKS (5 GEOGRAPHIC ZONES)
    # =========================================================================
    logger.info("--- Evaluating Protocol B: Contiguous Geographic Spatial Blocks ---")
    df_block_splits["dt"] = pd.to_datetime(df_block_splits["date"])
    df_block_splits["month"] = df_block_splits["dt"].dt.month

    for block_name in sorted(df_block_splits["geo_block"].unique()):
        test_df = df_block_splits[df_block_splits["geo_block"] == block_name].copy().reset_index(drop=True)
        train_df = df_block_splits[df_block_splits["geo_block"] != block_name].copy().reset_index(drop=True)

        global_mean = float(train_df["target_aqi_overpass"].mean())
        monthly_means = train_df.groupby("month")["target_aqi_overpass"].mean().to_dict()

        test_y = test_df["target_aqi_overpass"].values
        test_sids = test_df["station_id"].values

        pred_idw = np.zeros(len(test_df), dtype=float)
        pred_pers = np.full(len(test_df), np.nan, dtype=float)
        pred_clim_global = np.full(len(test_df), global_mean, dtype=float)
        pred_clim_monthly = test_df["month"].map(lambda m: monthly_means.get(m, global_mean)).values

        train_by_date = {dt: grp for dt, grp in train_df.groupby("date")}

        for dt_val, group in test_df.groupby("date"):
            test_indices = group.index.values
            t_coords = group[["sin_x", "sin_y"]].values

            if dt_val in train_by_date:
                tr_group = train_by_date[dt_val]
                tr_coords = tr_group[["sin_x", "sin_y"]].values
                tr_vals = tr_group["target_aqi_overpass"].values
                p_idw = compute_idw_prediction(t_coords, tr_coords, tr_vals, power=2.0, fallback_value=global_mean)
            else:
                p_idw = np.full(len(group), global_mean)

            pred_idw[test_indices] = p_idw

        for i, (sid, dt_val) in enumerate(zip(test_sids, test_df["dt"])):
            prev_d = dt_val - pd.Timedelta(days=1)
            if (sid, prev_d) in persistence_lookup:
                pred_pers[i] = persistence_lookup[(sid, prev_d)]

        for i, (idx, row) in enumerate(test_df.iterrows()):
            all_pred_records.append({
                "protocol": "Protocol_B_Spatial_Block",
                "split_name": block_name,
                "fold_id": block_name,
                "station_id": row["station_id"],
                "date": row["date"],
                "y_true": float(test_y[i]),
                "pred_idw": float(pred_idw[i]),
                "pred_persistence": float(pred_pers[i]) if not np.isnan(pred_pers[i]) else None,
                "pred_clim_global": float(pred_clim_global[i]),
                "pred_clim_monthly": float(pred_clim_monthly[i])
            })

        m_idw = compute_metrics(test_y, pred_idw)
        m_pers = compute_metrics(test_y, pred_pers)
        m_clim_g = compute_metrics(test_y, pred_clim_global)
        m_clim_m = compute_metrics(test_y, pred_clim_monthly)

        for b_name, m_dict in [
            ("IDW_Spatial", m_idw),
            ("Temporal_Persistence", m_pers),
            ("Climatology_Global", m_clim_g),
            ("Climatology_Monthly", m_clim_m)
        ]:
            rec = {
                "protocol": "Protocol_B_Spatial_Block",
                "split_name": block_name,
                "fold_id": block_name,
                "baseline_name": b_name,
                **m_dict
            }
            del rec["confusion_matrix"]
            fold_metric_records.append(rec)

        logger.info(f"{block_name} ({len(test_df):,} samples) | IDW MAE: {m_idw['mae']} | Pers MAE: {m_pers['mae']} | Monthly Clim MAE: {m_clim_m['mae']}")

    # =========================================================================
    # PROTOCOL C: BUFFERED SPATIAL HOLDOUT (5.0 km & 10.0 km)
    # =========================================================================
    logger.info("--- Evaluating Protocol C: Buffered Spatial Holdouts ---")
    # Attach coordinates to buffered splits
    df_buf_splits["sin_x"] = df_buf_splits["station_id"].map(lambda sid: stn_coords[sid]["sin_x"])
    df_buf_splits["sin_y"] = df_buf_splits["station_id"].map(lambda sid: stn_coords[sid]["sin_y"])
    df_buf_splits["dt"] = pd.to_datetime(df_buf_splits["date"])
    df_buf_splits["month"] = df_buf_splits["dt"].dt.month

    for buf_km in [5.0, 10.0]:
        for block_name in sorted(df_buf_splits["heldout_block"].unique()):
            sub_df = df_buf_splits[(df_buf_splits["buffer_km"] == buf_km) & (df_buf_splits["heldout_block"] == block_name)]
            test_df = sub_df[sub_df["split_role"] == "TEST"].copy().reset_index(drop=True)
            train_df = sub_df[sub_df["split_role"] == "TRAIN_RETAINED"].copy().reset_index(drop=True)

            global_mean = float(train_df["target_aqi_overpass"].mean()) if len(train_df) > 0 else 200.0
            monthly_means = train_df.groupby("month")["target_aqi_overpass"].mean().to_dict()

            test_y = test_df["target_aqi_overpass"].values
            test_sids = test_df["station_id"].values

            pred_idw = np.zeros(len(test_df), dtype=float)
            pred_pers = np.full(len(test_df), np.nan, dtype=float)
            pred_clim_global = np.full(len(test_df), global_mean, dtype=float)
            pred_clim_monthly = test_df["month"].map(lambda m: monthly_means.get(m, global_mean)).values

            train_by_date = {dt: grp for dt, grp in train_df.groupby("date")}

            for dt_val, group in test_df.groupby("date"):
                test_indices = group.index.values
                t_coords = group[["sin_x", "sin_y"]].values

                if dt_val in train_by_date:
                    tr_group = train_by_date[dt_val]
                    tr_coords = tr_group[["sin_x", "sin_y"]].values
                    tr_vals = tr_group["target_aqi_overpass"].values
                    p_idw = compute_idw_prediction(t_coords, tr_coords, tr_vals, power=2.0, fallback_value=global_mean)
                else:
                    p_idw = np.full(len(group), global_mean)

                pred_idw[test_indices] = p_idw

            for i, (sid, dt_val) in enumerate(zip(test_sids, test_df["dt"])):
                prev_d = dt_val - pd.Timedelta(days=1)
                if (sid, prev_d) in persistence_lookup:
                    pred_pers[i] = persistence_lookup[(sid, prev_d)]

            m_idw = compute_metrics(test_y, pred_idw)
            m_pers = compute_metrics(test_y, pred_pers)
            m_clim_g = compute_metrics(test_y, pred_clim_global)
            m_clim_m = compute_metrics(test_y, pred_clim_monthly)

            for b_name, m_dict in [
                ("IDW_Spatial", m_idw),
                ("Temporal_Persistence", m_pers),
                ("Climatology_Global", m_clim_g),
                ("Climatology_Monthly", m_clim_m)
            ]:
                rec = {
                    "protocol": f"Protocol_C_Buffered_{buf_km:.0f}km",
                    "split_name": f"{block_name}_{buf_km:.0f}km",
                    "fold_id": f"{block_name}_{buf_km:.0f}km",
                    "baseline_name": b_name,
                    **m_dict
                }
                del rec["confusion_matrix"]
                fold_metric_records.append(rec)

            logger.info(f"{block_name} {buf_km}km ({len(test_df):,} test, {len(train_df):,} retained) | IDW MAE: {m_idw['mae']} | Clim MAE: {m_clim_m['mae']}")

    # =========================================================================
    # PROTOCOL D: TEMPORAL OUT-OF-TIME SEASONAL HOLDOUTS
    # =========================================================================
    logger.info("--- Evaluating Protocol D: Temporal Seasonal Holdouts ---")
    df_temp_splits["dt"] = pd.to_datetime(df_temp_splits["date"])
    df_temp_splits["month"] = df_temp_splits["dt"].dt.month

    for season_name in ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]:
        test_df = df_temp_splits[df_temp_splits["season"] == season_name].copy().reset_index(drop=True)
        train_df = df_temp_splits[df_temp_splits["season"] != season_name].copy().reset_index(drop=True)

        global_mean = float(train_df["target_aqi_overpass"].mean())
        monthly_means = train_df.groupby("month")["target_aqi_overpass"].mean().to_dict()

        test_y = test_df["target_aqi_overpass"].values
        test_sids = test_df["station_id"].values

        pred_pers = np.full(len(test_df), np.nan, dtype=float)
        pred_clim_global = np.full(len(test_df), global_mean, dtype=float)
        pred_clim_monthly = test_df["month"].map(lambda m: monthly_means.get(m, global_mean)).values

        # For temporal holdout, within-day spatial IDW across stations active on that day
        # (demonstrating spatial interpolation during unseen seasons)
        pred_idw = np.zeros(len(test_df), dtype=float)
        for dt_val, group in test_df.groupby("date"):
            test_indices = group.index.values
            t_coords = group[["sin_x", "sin_y"]].values
            t_vals = group["target_aqi_overpass"].values
            n_stns = len(group)
            
            # Leave-one-station-out on that day
            if n_stns >= 2:
                for local_i in range(n_stns):
                    mask = np.ones(n_stns, dtype=bool)
                    mask[local_i] = False
                    p = compute_idw_prediction(
                        t_coords[local_i:local_i+1],
                        t_coords[mask],
                        t_vals[mask],
                        power=2.0,
                        fallback_value=global_mean
                    )
                    pred_idw[test_indices[local_i]] = p[0]
            else:
                pred_idw[test_indices] = global_mean

        for i, (sid, dt_val) in enumerate(zip(test_sids, test_df["dt"])):
            prev_d = dt_val - pd.Timedelta(days=1)
            if (sid, prev_d) in persistence_lookup:
                pred_pers[i] = persistence_lookup[(sid, prev_d)]

        for i, (idx, row) in enumerate(test_df.iterrows()):
            all_pred_records.append({
                "protocol": "Protocol_D_Temporal_Holdout",
                "split_name": season_name,
                "fold_id": season_name,
                "station_id": row["station_id"],
                "date": row["date"],
                "y_true": float(test_y[i]),
                "pred_idw": float(pred_idw[i]),
                "pred_persistence": float(pred_pers[i]) if not np.isnan(pred_pers[i]) else None,
                "pred_clim_global": float(pred_clim_global[i]),
                "pred_clim_monthly": float(pred_clim_monthly[i])
            })

        m_idw = compute_metrics(test_y, pred_idw)
        m_pers = compute_metrics(test_y, pred_pers)
        m_clim_g = compute_metrics(test_y, pred_clim_global)
        m_clim_m = compute_metrics(test_y, pred_clim_monthly)

        for b_name, m_dict in [
            ("IDW_Spatial_Concurrent", m_idw),
            ("Temporal_Persistence", m_pers),
            ("Climatology_Global", m_clim_g),
            ("Climatology_Monthly", m_clim_m)
        ]:
            rec = {
                "protocol": "Protocol_D_Temporal_Holdout",
                "split_name": season_name,
                "fold_id": season_name,
                "baseline_name": b_name,
                **m_dict
            }
            del rec["confusion_matrix"]
            fold_metric_records.append(rec)

        logger.info(f"{season_name} ({len(test_df):,} samples) | Pers MAE: {m_pers['mae']} | Monthly Clim MAE: {m_clim_m['mae']} | Concurrent IDW MAE: {m_idw['mae']}")

    # =========================================================================
    # POOLED OVERALL PROTOCOL METRICS
    # =========================================================================
    logger.info("--- Computing Overall Pooled Baseline Metrics ---")
    df_preds = pd.DataFrame(all_pred_records)
    
    overall_summary = {
        "metadata": {
            "milestone": "Checkpoint 3-F (CP3-F: Baseline Benchmarking)",
            "created_at": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - start_time, 2),
            "total_delhi_evaluation_population": len(df_manifest),
            "eligible_delhi_stations": int(df_manifest["station_id"].nunique()),
            "idw_power": 2.0,
            "metric_crs": "MODIS Sinusoidal Tile h24v06 (Meters)"
        },
        "protocol_a_station_grouped_cv": {},
        "protocol_b_spatial_blocks": {},
        "protocol_c_buffered_5km": {},
        "protocol_c_buffered_10km": {},
        "protocol_d_temporal_seasons": {}
    }

    # Protocol A pooled
    proto_a_preds = df_preds[df_preds["protocol"] == "Protocol_A_Station_Grouped_5Fold"]
    y_true_a = proto_a_preds["y_true"].values
    overall_summary["protocol_a_station_grouped_cv"] = {
        "IDW_Spatial": compute_metrics(y_true_a, proto_a_preds["pred_idw"].values),
        "Temporal_Persistence": compute_metrics(y_true_a, proto_a_preds["pred_persistence"].values),
        "Climatology_Global": compute_metrics(y_true_a, proto_a_preds["pred_clim_global"].values),
        "Climatology_Monthly": compute_metrics(y_true_a, proto_a_preds["pred_clim_monthly"].values)
    }

    # Protocol B pooled
    proto_b_preds = df_preds[df_preds["protocol"] == "Protocol_B_Spatial_Block"]
    y_true_b = proto_b_preds["y_true"].values
    overall_summary["protocol_b_spatial_blocks"] = {
        "IDW_Spatial": compute_metrics(y_true_b, proto_b_preds["pred_idw"].values),
        "Temporal_Persistence": compute_metrics(y_true_b, proto_b_preds["pred_persistence"].values),
        "Climatology_Global": compute_metrics(y_true_b, proto_b_preds["pred_clim_global"].values),
        "Climatology_Monthly": compute_metrics(y_true_b, proto_b_preds["pred_clim_monthly"].values)
    }

    # Protocol C pooled
    df_fold_metrics = pd.DataFrame(fold_metric_records)
    for buf_km in [5.0, 10.0]:
        sub_m = df_fold_metrics[df_fold_metrics["protocol"] == f"Protocol_C_Buffered_{buf_km:.0f}km"]
        summary_key = f"protocol_c_buffered_{buf_km:.0f}km"
        for b_name in sub_m["baseline_name"].unique():
            bm = sub_m[sub_m["baseline_name"] == b_name]
            overall_summary[summary_key][b_name] = {
                "mean_mae": round(float(bm["mae"].mean()), 2),
                "mean_rmse": round(float(bm["rmse"].mean()), 2),
                "mean_r2": round(float(bm["r2"].mean()), 4),
                "mean_bias": round(float(bm["bias"].mean()), 2),
                "mean_accuracy": round(float(bm["accuracy"].mean()), 4),
                "mean_macro_f1": round(float(bm["macro_f1"].mean()), 4)
            }

    # Protocol D pooled
    sub_d = df_fold_metrics[df_fold_metrics["protocol"] == "Protocol_D_Temporal_Holdout"]
    for b_name in sub_d["baseline_name"].unique():
        bm = sub_d[sub_d["baseline_name"] == b_name]
        overall_summary["protocol_d_temporal_seasons"][b_name] = {
            "mean_mae": round(float(bm["mae"].mean()), 2),
            "mean_rmse": round(float(bm["rmse"].mean()), 2),
            "mean_r2": round(float(bm["r2"].mean()), 4),
            "mean_bias": round(float(bm["bias"].mean()), 2),
            "mean_accuracy": round(float(bm["accuracy"].mean()), 4),
            "mean_macro_f1": round(float(bm["macro_f1"].mean()), 4)
        }

    # Save summary json
    out_metrics_json = METRICS_DIR / "baseline_benchmark_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(overall_summary, f, indent=2)
    logger.info(f"Saved baseline benchmark summary metrics: {out_metrics_json}")

    # Save fold metrics parquet
    out_fold_metrics_parquet = METRICS_DIR / "baseline_fold_metrics.parquet"
    df_fold_metrics.to_parquet(out_fold_metrics_parquet, index=False, compression="snappy")
    logger.info(f"Saved baseline fold metrics parquet: {out_fold_metrics_parquet} ({len(df_fold_metrics)} rows)")

    # Save predictions parquet
    out_preds_parquet = EVAL_DIR / "baseline_predictions.parquet"
    df_preds.to_parquet(out_preds_parquet, index=False, compression="snappy")
    logger.info(f"Saved baseline predictions parquet: {out_preds_parquet} ({len(df_preds):,} rows)")

    # =========================================================================
    # CLASS DISTRIBUTION TABLE
    # =========================================================================
    logger.info("--- Generating Evaluation Class Distribution Table ---")
    class_dist_records = []

    def get_class_counts(series: pd.Series, split_context: str, partition_name: str, total_n: int):
        cats = series.map(classify_naqi_category)
        counts = cats.value_counts().to_dict()
        for cat in NAQI_CLASSES:
            cnt = counts.get(cat, 0)
            class_dist_records.append({
                "split_context": split_context,
                "partition_name": str(partition_name),
                "naqi_category": cat,
                "sample_count": int(cnt),
                "partition_total": int(total_n),
                "percentage": round(float(cnt / total_n * 100.0), 2) if total_n > 0 else 0.0
            })

    # Total Evaluation Population
    get_class_counts(df_manifest["target_aqi_overpass"], "Total_Population", "All_Delhi_Valid", len(df_manifest))

    # Protocol A Folds
    for f in range(5):
        sub = df_stn_splits[df_stn_splits["fold"] == f]
        get_class_counts(sub["target_aqi_overpass"], "Protocol_A_Station_Grouped", f"Fold_{f}", len(sub))

    # Protocol B Blocks
    for b in sorted(df_block_splits["geo_block"].unique()):
        sub = df_block_splits[df_block_splits["geo_block"] == b]
        get_class_counts(sub["target_aqi_overpass"], "Protocol_B_Spatial_Block", b, len(sub))

    # Protocol D Seasons
    for s in ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]:
        sub = df_temp_splits[df_temp_splits["season"] == s]
        get_class_counts(sub["target_aqi_overpass"], "Protocol_D_Temporal_Holdout", s, len(sub))

    df_class_dist = pd.DataFrame(class_dist_records)
    out_class_dist_parquet = METRICS_DIR / "evaluation_class_distribution.parquet"
    df_class_dist.to_parquet(out_class_dist_parquet, index=False, compression="snappy")
    logger.info(f"Saved evaluation class distribution table: {out_class_dist_parquet} ({len(df_class_dist)} rows)")

    logger.info(f"=== Baseline Benchmarking Successfully Completed in {time.time() - start_time:.2f}s ===")
    return overall_summary, df_fold_metrics, df_class_dist


if __name__ == "__main__":
    run_baseline_benchmarking()
