"""
IDW Spatial Interpolation Benchmark & Leave-One-Station-Out (LOSO) Validation.
Milestone: Checkpoint 3-C (CP3-C)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Performs:
1. Authentic IDW (Inverse Distance Weighting, p=2) spatial interpolation using projected Euclidean distance in meters.
2. Leakage-free Leave-One-Station-Out (LOSO) cross-validation across all 38 eligible Delhi stations.
3. Strict Leave-One-Location-Out (LOLO) cross-validation excluding collocated monitors (>100m).
4. Validation metrics: MAE, RMSE, Mean Error (Bias), R2, and sample sizes.
5. Grid-level spatial benchmark surfaces on representative seasonal dates.

Outputs:
- data/processed/ground_targets/idw_loso_validation_predictions.parquet
- outputs/metrics/idw_validation_metrics.json
- data/processed/ground_targets/idw_seasonal_benchmark_surfaces.parquet
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pyproj

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import PROCESSED_DATA_DIR, OUTPUTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3C_IDWBenchmark")

TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
METRICS_DIR = OUTPUTS_DIR / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

STATION_TARGETS_PARQUET = TARGETS_DIR / "ground_station_targets_daily.parquet"
STATION_META_PARQUET = TARGETS_DIR / "ground_stations_metadata.parquet"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"


def run_idw_benchmark(power: float = 2.0, min_neighbors: int = 3):
    logger.info("Starting IDW Spatial Interpolation & LOSO Validation Benchmark...")
    
    # 1. Load Station Targets and Metadata
    df_targets = pd.read_parquet(STATION_TARGETS_PARQUET)
    df_meta = pd.read_parquet(STATION_META_PARQUET)
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    
    # Filter for eligible Delhi stations with valid overpass targets
    delhi_valid = df_targets[
        df_targets["is_eligible_delhi_evaluation"] & 
        df_targets["target_aqi_overpass"].notna()
    ].copy()
    
    # Attach projected coordinates from metadata
    meta_coords = df_meta.set_index("station_id")[["sin_x", "sin_y"]].to_dict(orient="index")
    delhi_valid["sin_x"] = delhi_valid["station_id"].map(lambda sid: meta_coords[sid]["sin_x"])
    delhi_valid["sin_y"] = delhi_valid["station_id"].map(lambda sid: meta_coords[sid]["sin_y"])
    
    logger.info(f"Loaded {len(delhi_valid):,} valid Delhi station-day targets across {delhi_valid['station_id'].nunique()} stations")
    
    # 2. Leave-One-Station-Out (LOSO) and Leave-One-Location-Out (LOLO)
    loso_records = []
    
    for dt, group in delhi_valid.groupby("date"):
        n_stations = len(group)
        if n_stations < min_neighbors:
            continue
            
        coords = group[["sin_x", "sin_y"]].values
        vals = group["target_aqi_overpass"].values
        sids = group["station_id"].values
        snames = group["station_name"].values
        lats = group["latitude"].values
        lons = group["longitude"].values
        
        for i in range(n_stations):
            target_val = vals[i]
            x_i, y_i = coords[i]
            
            # Distance in projected meters to all other stations
            dx = coords[:, 0] - x_i
            dy = coords[:, 1] - y_i
            dist = np.sqrt(dx**2 + dy**2)
            
            # --- Standard LOSO (Hold out station i only) ---
            loso_mask = np.ones(n_stations, dtype=bool)
            loso_mask[i] = False
            
            other_dist_loso = dist[loso_mask]
            other_vals_loso = vals[loso_mask]
            
            zero_dist_loso = other_dist_loso < 1.0  # e.g. collocated monitor
            if np.any(zero_dist_loso):
                pred_loso = float(np.mean(other_vals_loso[zero_dist_loso]))
            else:
                w_loso = 1.0 / (other_dist_loso ** power)
                pred_loso = float(np.sum(w_loso * other_vals_loso) / np.sum(w_loso))
                
            # --- Strict LOLO (Hold out station i AND any collocated monitor within 100m) ---
            lolo_mask = (dist > 100.0)
            if np.sum(lolo_mask) >= 2:
                other_dist_lolo = dist[lolo_mask]
                other_vals_lolo = vals[lolo_mask]
                w_lolo = 1.0 / (other_dist_lolo ** power)
                pred_lolo = float(np.sum(w_lolo * other_vals_lolo) / np.sum(w_lolo))
            else:
                pred_lolo = pred_loso
                
            loso_records.append({
                "date": dt,
                "station_id": sids[i],
                "station_name": snames[i],
                "latitude": float(lats[i]),
                "longitude": float(lons[i]),
                "actual_aqi_overpass": float(target_val),
                "predicted_aqi_overpass_loso": round(pred_loso, 2),
                "loso_error": round(pred_loso - target_val, 2),
                "predicted_aqi_overpass_lolo": round(pred_lolo, 2),
                "lolo_error": round(pred_lolo - target_val, 2),
                "n_predictor_stations": int(n_stations - 1)
            })
            
    df_loso = pd.DataFrame(loso_records)
    out_loso_parquet = TARGETS_DIR / "idw_loso_validation_predictions.parquet"
    df_loso.to_parquet(out_loso_parquet, index=False, compression="snappy")
    logger.info(f"Saved LOSO validation predictions: {out_loso_parquet} ({len(df_loso):,} predictions)")
    
    # 3. Calculate Validation Metrics
    # Standard LOSO
    y_true = df_loso["actual_aqi_overpass"].values
    y_pred_loso = df_loso["predicted_aqi_overpass_loso"].values
    y_pred_lolo = df_loso["predicted_aqi_overpass_lolo"].values
    
    def compute_metrics(y_t, y_p):
        err = y_p - y_t
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        bias = float(np.mean(err))
        ss_res = np.sum((y_t - y_p)**2)
        ss_tot = np.sum((y_t - np.mean(y_t))**2)
        r2 = float(1.0 - ss_res / ss_tot)
        mape = float(np.mean(np.abs(err / np.maximum(y_t, 1.0))) * 100.0)
        return {"mae": round(mae, 2), "rmse": round(rmse, 2), "bias": round(bias, 2), "r2": round(r2, 4), "mape_pct": round(mape, 2)}
        
    metrics_loso = compute_metrics(y_true, y_pred_loso)
    metrics_lolo = compute_metrics(y_true, y_pred_lolo)
    
    validation_summary = {
        "model": "Inverse Distance Weighting (IDW)",
        "distance_metric": "Projected Euclidean Distance in Meters (Sinusoidal Tile h24v06)",
        "distance_power": power,
        "evaluation_strategy": "Leave-One-Station-Out (LOSO) & Leave-One-Location-Out (LOLO)",
        "total_evaluated_predictions": len(df_loso),
        "total_evaluated_stations": int(df_loso["station_id"].nunique()),
        "total_evaluated_dates": int(df_loso["date"].nunique()),
        "standard_loso_metrics": metrics_loso,
        "strict_lolo_metrics": metrics_lolo,
        "interpretation": "Spatial baseline benchmark showing spatial autocorrelation and interpolation accuracy of ground network"
    }
    
    out_metrics_json = METRICS_DIR / "idw_validation_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(validation_summary, f, indent=2)
    logger.info(f"Saved IDW validation metrics: {out_metrics_json}")
    
    # 4. Generate Spatial Benchmark Surface on Representative Dates
    logger.info("Generating IDW spatial benchmark surface on representative dates...")
    sample_dates = ["2023-01-15", "2023-05-10", "2023-08-15", "2023-11-05"]
    
    # Setup transformer for master grid centroids
    transformer = pyproj.Transformer.from_proj(
        pyproj.Proj("EPSG:4326"),
        pyproj.Proj("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"),
        always_xy=True
    )
    gx, gy = transformer.transform(df_grid["centroid_lon"].values, df_grid["centroid_lat"].values)
    grid_coords = np.column_stack([gx, gy])
    
    surface_records = []
    for s_date in sample_dates:
        day_obs = delhi_valid[delhi_valid["date"] == s_date]
        if len(day_obs) < min_neighbors:
            continue
            
        s_coords = day_obs[["sin_x", "sin_y"]].values
        s_vals = day_obs["target_aqi_overpass"].values
        
        # Vectorized IDW across all 3,116 cells
        # Distance matrix (3116, N_stations)
        dx = grid_coords[:, 0:1] - s_coords[:, 0]
        dy = grid_coords[:, 1:2] - s_coords[:, 1]
        dist_mat = np.sqrt(dx**2 + dy**2)
        
        # Zero-distance handling
        exact_zero_mask = (dist_mat < 1.0)
        weights = 1.0 / (np.maximum(dist_mat, 1.0) ** power)
        
        idw_preds = np.sum(weights * s_vals, axis=1) / np.sum(weights, axis=1)
        
        # If exact zero distance exists, use station value directly
        for row_idx in np.where(exact_zero_mask.any(axis=1))[0]:
            col_idx = np.where(exact_zero_mask[row_idx])[0][0]
            idw_preds[row_idx] = s_vals[col_idx]
            
        for cid, pred_val in zip(df_grid["cell_id"], idw_preds):
            surface_records.append({
                "cell_id": cid,
                "date": s_date,
                "idw_benchmark_aqi": round(float(pred_val), 2),
                "is_inside_nct_polygon": bool(df_grid.loc[df_grid["cell_id"] == cid, "is_inside_nct_polygon"].iloc[0]),
                "active_stations_count": len(day_obs)
            })
            
    df_surfaces = pd.DataFrame(surface_records)
    out_surfaces_parquet = TARGETS_DIR / "idw_seasonal_benchmark_surfaces.parquet"
    df_surfaces.to_parquet(out_surfaces_parquet, index=False, compression="snappy")
    logger.info(f"Saved seasonal IDW benchmark surfaces: {out_surfaces_parquet} ({len(df_surfaces):,} cell-days)")
    
    logger.info("=== IDW Benchmark & LOSO Validation Complete ===")
    logger.info(f"  Standard LOSO MAE: {metrics_loso['mae']} AQI | RMSE: {metrics_loso['rmse']} | R2: {metrics_loso['r2']}")
    logger.info(f"  Strict LOLO MAE:   {metrics_lolo['mae']} AQI | RMSE: {metrics_lolo['rmse']} | R2: {metrics_lolo['r2']}")
    
    return df_loso, validation_summary, df_surfaces


if __name__ == "__main__":
    run_idw_benchmark()
