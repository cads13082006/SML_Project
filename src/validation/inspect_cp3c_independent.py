import json
import numpy as np
import pandas as pd
from pathlib import Path

# Paths
GROUND_DIR = Path("data/processed/ground_targets")
META_PATH = GROUND_DIR / "ground_stations_metadata.parquet"
STATION_TARGETS_PATH = GROUND_DIR / "ground_station_targets_daily.parquet"
GRID_TARGETS_PATH = GROUND_DIR / "ground_grid_targets_daily.parquet"
LOSO_PATH = GROUND_DIR / "idw_loso_validation_predictions.parquet"
BENCHMARK_PATH = GROUND_DIR / "idw_seasonal_benchmark_surfaces.parquet"
METRICS_PATH = Path("outputs/metrics/idw_validation_metrics.json")
MASTER_GRID_PATH = Path("data/processed/master_grid_geometry.parquet")
RAW_CPCB_CSV = Path("data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv")

results = {}

# 1. Inspect Files existence & sizes
files = {
    "metadata": META_PATH,
    "station_targets": STATION_TARGETS_PATH,
    "grid_targets": GRID_TARGETS_PATH,
    "loso_predictions": LOSO_PATH,
    "benchmark_surfaces": BENCHMARK_PATH,
    "metrics_json": METRICS_PATH,
    "master_grid": MASTER_GRID_PATH,
    "raw_cpcb": RAW_CPCB_CSV
}
file_info = {k: {"exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0} for k, p in files.items()}
results["file_info"] = file_info

# Load dataframes
meta = pd.read_parquet(META_PATH)
station_targets = pd.read_parquet(STATION_TARGETS_PATH)
grid_targets = pd.read_parquet(GRID_TARGETS_PATH)
loso = pd.read_parquet(LOSO_PATH)
metrics = json.loads(METRICS_PATH.read_text())
grid = pd.read_parquet(MASTER_GRID_PATH)

# Item 1 & 2: Station counts, eligible Delhi stations, Aya Nagar
total_stations = len(meta)
eligible_stations = meta[meta["is_eligible_delhi_evaluation"]]
excluded_stations = meta[~meta["is_eligible_delhi_evaluation"]]
aya_nagar = excluded_stations[excluded_stations["station_id"] == "CPCB_DEL_004"]

results["station_counts"] = {
    "total_stations": total_stations,
    "eligible_delhi_stations": len(eligible_stations),
    "excluded_stations_count": len(excluded_stations),
    "excluded_station_name": excluded_stations["station_name"].iloc[0],
    "excluded_station_inside_delhi": bool(excluded_stations["is_inside_nct_polygon"].iloc[0]),
    "excluded_station_eligible": bool(excluded_stations["is_eligible_delhi_evaluation"].iloc[0]),
}

# Aya Nagar in LOSO
aya_in_loso_count = int((loso["station_id"] == "CPCB_DEL_004").sum())
results["aya_in_loso_count"] = aya_in_loso_count

# Item 3: Overpass target >= 2 valid hours
overpass_valid = station_targets[station_targets["target_aqi_overpass"].notna()]
overpass_nan = station_targets[station_targets["target_aqi_overpass"].isna()]
results["overpass_target_check"] = {
    "min_valid_hours_when_target_notna": int(overpass_valid["valid_overpass_hours_count"].min()),
    "max_valid_hours_when_target_isna": int(overpass_nan["valid_overpass_hours_count"].max()),
    "total_station_days": len(station_targets),
    "valid_overpass_station_days": len(overpass_valid),
    "nan_overpass_station_days": len(overpass_nan),
    "overpass_rule_holds": bool((overpass_valid["valid_overpass_hours_count"] >= 2).all() and (overpass_nan["valid_overpass_hours_count"] < 2).all())
}

# Item 4: Daily target >= 16 valid hours
daily_valid = station_targets[station_targets["target_aqi_daily_mean"].notna()]
daily_nan = station_targets[station_targets["target_aqi_daily_mean"].isna()]
results["daily_target_check"] = {
    "min_valid_hours_when_target_notna": int(daily_valid["valid_daily_hours_count"].min()),
    "max_valid_hours_when_target_isna": int(daily_nan["valid_daily_hours_count"].max()),
    "valid_daily_station_days": len(daily_valid),
    "nan_daily_station_days": len(daily_nan),
    "daily_rule_holds": bool((daily_valid["valid_daily_hours_count"] >= 16).all() and (daily_nan["valid_daily_hours_count"] < 16).all())
}

# Item 5: Missing values are NaN, not zero
results["missingness_semantics"] = {
    "target_aqi_overpass_zero_count": int((station_targets["target_aqi_overpass"] == 0.0).sum()),
    "target_aqi_daily_zero_count": int((station_targets["target_aqi_daily_mean"] == 0.0).sum()),
    "category_when_overpass_isna": bool(station_targets[station_targets["target_aqi_overpass"].isna()]["target_aqi_overpass_category"].isna().all()),
    "category_when_daily_isna": bool(station_targets[station_targets["target_aqi_daily_mean"].isna()]["target_aqi_daily_category"].isna().all()),
}

# Item 6: AQI category boundaries
# Good: 0-50, Satisfactory: 51-100, Moderate: 101-200, Poor: 201-300, Very Poor: 301-400, Severe: >400
def verify_categories(df, col_val, col_cat):
    sub = df[df[col_val].notna()]
    mismatches = 0
    for val, cat in zip(sub[col_val], sub[col_cat]):
        expected = None
        if val <= 50.0:
            expected = "Good"
        elif val <= 100.0:
            expected = "Satisfactory"
        elif val <= 200.0:
            expected = "Moderate"
        elif val <= 300.0:
            expected = "Poor"
        elif val <= 400.0:
            expected = "Very Poor"
        else:
            expected = "Severe"
        if cat != expected:
            mismatches += 1
    return mismatches

results["category_boundary_mismatches"] = {
    "overpass_mismatches": verify_categories(station_targets, "target_aqi_overpass", "target_aqi_overpass_category"),
    "daily_mismatches": verify_categories(station_targets, "target_aqi_daily_mean", "target_aqi_daily_category")
}

# Item 7: Station-to-grid assignments use actual geometry
master_cell_ids = set(grid["cell_id"])
meta_cells = set(meta["associated_cell_id"])
results["station_to_grid"] = {
    "all_cells_in_master_grid": meta_cells.issubset(master_cell_ids),
    "unique_associated_cells": len(meta_cells),
    "collocated_station_pairs": int(meta["associated_cell_id"].duplicated().sum()),
    "min_distance_m": float(meta["distance_to_cell_centroid_m"].min()),
    "mean_distance_m": float(meta["distance_to_cell_centroid_m"].mean()),
    "max_distance_m": float(meta["distance_to_cell_centroid_m"].max()),
    "distance_under_1km": bool((meta["distance_to_cell_centroid_m"] < 1000.0).all())
}

# Item 8 & 9: IDW uses proper distance in meters & LOSO excludes held-out station
# Check LOSO dataset
results["loso_verification"] = {
    "total_loso_predictions": len(loso),
    "unique_loso_stations": loso["station_id"].nunique(),
    "unique_loso_dates": loso["date"].nunique(),
    "min_donor_stations": int(loso["n_predictor_stations"].min()),
    "max_donor_stations": int(loso["n_predictor_stations"].max()),
}

# Item 10: Reported MAE 33.84 and R2 0.8172 reproduction
actual = loso["actual_aqi_overpass"].values
pred = loso["predicted_aqi_overpass_loso"].values
errors = pred - actual
mae = float(np.mean(np.abs(errors)))
rmse = float(np.sqrt(np.mean(errors ** 2)))
bias = float(np.mean(errors))
ss_res = float(np.sum(errors ** 2))
ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
r2 = float(1.0 - (ss_res / ss_tot))
mape = float(np.mean(np.abs(errors) / actual) * 100.0)

results["reproduced_loso_metrics"] = {
    "recomputed_mae": round(mae, 2),
    "reported_mae": metrics["standard_loso_metrics"]["mae"],
    "recomputed_rmse": round(rmse, 2),
    "reported_rmse": metrics["standard_loso_metrics"]["rmse"],
    "recomputed_bias": round(bias, 2),
    "reported_bias": metrics["standard_loso_metrics"]["bias"],
    "recomputed_r2": round(r2, 4),
    "reported_r2": metrics["standard_loso_metrics"]["r2"],
    "recomputed_mape": round(mape, 2),
    "reported_mape": metrics["standard_loso_metrics"]["mape_pct"],
    "mae_matches": round(mae, 2) == metrics["standard_loso_metrics"]["mae"],
    "r2_matches": round(r2, 4) == metrics["standard_loso_metrics"]["r2"]
}

# Item 11: Ground targets are NOT derived from satellite features
# Check columns of station_targets and grid_targets
satellite_keywords = ["modis", "aod", "s5p", "tropomi", "no2", "satellite"]
found_in_station_cols = [c for c in station_targets.columns if any(k in c.lower() for k in satellite_keywords)]
found_in_grid_cols = [c for c in grid_targets.columns if any(k in c.lower() for k in satellite_keywords)]
results["satellite_leakage_in_targets"] = {
    "station_target_satellite_columns": found_in_station_cols,
    "grid_target_satellite_columns": found_in_grid_cols,
    "clean_of_satellite": len(found_in_station_cols) == 0 and len(found_in_grid_cols) == 0
}

# Item 12: IDW outputs are separate from ground truth
results["idw_separation"] = {
    "idw_in_station_targets": any("idw" in c.lower() for c in station_targets.columns),
    "idw_in_grid_targets": any("idw" in c.lower() for c in grid_targets.columns),
    "idw_stored_separately": LOSO_PATH.exists() and BENCHMARK_PATH.exists()
}

# Print JSON summary
print(json.dumps(results, indent=2))
