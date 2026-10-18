"""
Authentic Ground Target Construction & Master Grid Association Pipeline.
Milestone: Checkpoint 3-C (CP3-C)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Constructs authentic supervised ground targets from CPCB/DPCC CAAQMS observations:
1. Overpass-window ground target: Mean hourly AQI (12:00, 13:00, 14:00 IST), requiring >= 2 valid hours.
2. Daily ground target: Mean hourly AQI (00:00 to 23:00 IST), requiring >= 16 valid hours.
3. NAQI category classification with exact boundary mapping.
4. Spatial association to CP3-A Master Grid cells with distance to centroid.
5. Preserves Aya Nagar while strictly excluding it from Delhi-only evaluation.

Outputs:
- data/processed/ground_targets/ground_stations_metadata.parquet
- data/processed/ground_targets/ground_stations_metadata.csv
- data/processed/ground_targets/ground_station_targets_daily.parquet
- data/processed/ground_targets/ground_grid_targets_daily.parquet
- data/processed/ground_targets/ground_targets_coverage_summary.csv
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pyproj
import shapely.geometry
from shapely.geometry import shape, Point

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3C_GroundTargets")

# Input files
GROUND_RAW_CSV = RAW_DATA_DIR / "ground_observations" / "cpcb_delhi_ground_stations_2023.csv"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"
DELHI_BOUNDARY_GEOJSON = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"

# Output directory
TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
TARGETS_DIR.mkdir(parents=True, exist_ok=True)

# Sinusoidal constants
UL_X = 6671703.118000
UL_Y = 3335851.559000
LR_X = 7783653.637667
LR_Y = 2223901.039333
DX = (LR_X - UL_X) / 1200.0  # 926.6254330558 m
DY = (UL_Y - LR_Y) / 1200.0  # 926.6254330558 m


def setup_transformer():
    return pyproj.Transformer.from_proj(
        pyproj.Proj("EPSG:4326"),
        pyproj.Proj("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"),
        always_xy=True
    )


def classify_naqi_category(aqi_val):
    """
    Classifies continuous AQI into official Indian NAQI categories.
    Exact boundary handling:
    [0, 50]: Good
    (50, 100]: Satisfactory
    (100, 200]: Moderate
    (200, 300]: Poor
    (300, 400]: Very Poor
    (400, 500+]: Severe
    NaN / None / < 0: None (strictly preserved as missing)
    """
    if pd.isna(aqi_val) or aqi_val < 0:
        return None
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


def process_ground_targets():
    logger.info("Starting Authentic Ground Target Construction...")
    
    # 1. Load source files
    df_raw = pd.read_csv(GROUND_RAW_CSV)
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    with open(DELHI_BOUNDARY_GEOJSON, "r") as f:
        delhi_geojson = json.load(f)
    delhi_polygon = shape(delhi_geojson["features"][0]["geometry"])
    
    logger.info(f"Loaded raw ground observations: {len(df_raw):,} rows across {df_raw['Station Name'].nunique()} stations")
    
    # 2. Build Master Grid lookup maps
    transformer = setup_transformer()
    grid_lookup = {(int(r), int(c)): cid for r, c, cid in zip(df_grid["sin_row"], df_grid["sin_col"], df_grid["cell_id"])}
    grid_centroids = {cid: (float(lat), float(lon)) for cid, lat, lon in zip(df_grid["cell_id"], df_grid["centroid_lat"], df_grid["centroid_lon"])}
    
    # 3. Build unique deterministic station identifiers
    unique_station_names = sorted(df_raw["Station Name"].unique())
    station_id_map = {name: f"CPCB_DEL_{i+1:03d}" for i, name in enumerate(unique_station_names)}
    
    # Extract agency from name
    def extract_agency(name):
        parts = name.split()
        return parts[-1] if len(parts) > 0 else "CPCB"
        
    # 4. Generate Station Metadata Table
    station_meta_records = []
    for s_name in unique_station_names:
        s_id = station_id_map[s_name]
        s_df = df_raw[df_raw["Station Name"] == s_name]
        lat = float(s_df["latitude"].iloc[0])
        lon = float(s_df["longitude"].iloc[0])
        land_use = s_df["land_use_context"].iloc[0] if "land_use_context" in s_df.columns else "Urban"
        agency = extract_agency(s_name)
        
        # Verify geometry against official Delhi polygon
        is_inside_polygon = bool(delhi_polygon.contains(Point(lon, lat)))
        # Aya Nagar exception: explicitly outside Delhi in Haryana
        if "Aya Nagar" in s_name:
            is_inside_polygon = False
            is_eligible_delhi = False
        else:
            is_eligible_delhi = is_inside_polygon
            
        # Project station coordinate to Sinusoidal
        x, y = transformer.transform(lon, lat)
        r = int(np.round((UL_Y - y) / DY - 0.5))
        c = int(np.round((x - UL_X) / DX - 0.5))
        cell_id = grid_lookup.get((r, c), "OUTSIDE_GRID")
        
        if cell_id != "OUTSIDE_GRID":
            c_lat, c_lon = grid_centroids[cell_id]
            c_x, c_y = transformer.transform(c_lon, c_lat)
            dist_m = float(np.sqrt((x - c_x)**2 + (y - c_y)**2))
        else:
            c_lat, c_lon = np.nan, np.nan
            dist_m = np.nan
            
        station_meta_records.append({
            "station_id": s_id,
            "station_name": s_name,
            "agency": agency,
            "latitude": lat,
            "longitude": lon,
            "sin_x": float(x),
            "sin_y": float(y),
            "land_use_context": land_use,
            "is_inside_nct_polygon": is_inside_polygon,
            "is_eligible_delhi_evaluation": is_eligible_delhi,
            "associated_cell_id": cell_id,
            "cell_centroid_lat": c_lat,
            "cell_centroid_lon": c_lon,
            "distance_to_cell_centroid_m": round(dist_m, 2),
            "total_recorded_days_2023": len(s_df)
        })
        
    df_meta = pd.DataFrame(station_meta_records)
    
    # 5. Process Station-Day Ground Targets
    hour_cols = [f"{h:02d}:00:00" for h in range(24)]
    overpass_cols = ["12:00:00", "13:00:00", "14:00:00"]
    
    # Overpass target: mean of 12:00, 13:00, 14:00 requiring >= 2 valid hours
    valid_overpass_counts = df_raw[overpass_cols].notna().sum(axis=1)
    overpass_means = df_raw[overpass_cols].mean(axis=1)
    target_overpass = np.where(valid_overpass_counts >= 2, overpass_means, np.nan)
    
    # Daily target: mean of 00:00-23:00 requiring >= 16 valid hours
    valid_daily_counts = df_raw[hour_cols].notna().sum(axis=1)
    daily_means = df_raw[hour_cols].mean(axis=1)
    target_daily = np.where(valid_daily_counts >= 16, daily_means, np.nan)
    
    # Assemble station-day targets dataframe
    df_targets = pd.DataFrame({
        "station_id": df_raw["Station Name"].map(station_id_map),
        "station_name": df_raw["Station Name"],
        "date": df_raw["Date"],
        "day_of_year": pd.to_datetime(df_raw["Date"]).dt.dayofyear.astype(np.int16),
        "latitude": df_raw["latitude"].astype(np.float32),
        "longitude": df_raw["longitude"].astype(np.float32),
        "is_inside_nct_polygon": df_raw["Station Name"].map(lambda n: df_meta.loc[df_meta["station_name"] == n, "is_inside_nct_polygon"].iloc[0]),
        "is_eligible_delhi_evaluation": df_raw["Station Name"].map(lambda n: df_meta.loc[df_meta["station_name"] == n, "is_eligible_delhi_evaluation"].iloc[0]),
        "associated_cell_id": df_raw["Station Name"].map(lambda n: df_meta.loc[df_meta["station_name"] == n, "associated_cell_id"].iloc[0]),
        "hour_12_aqi": df_raw["12:00:00"].astype(np.float32),
        "hour_13_aqi": df_raw["13:00:00"].astype(np.float32),
        "hour_14_aqi": df_raw["14:00:00"].astype(np.float32),
        "valid_overpass_hours_count": valid_overpass_counts.astype(np.uint8),
        "target_aqi_overpass": target_overpass.astype(np.float32),
        "target_aqi_overpass_category": [classify_naqi_category(v) for v in target_overpass],
        "valid_daily_hours_count": valid_daily_counts.astype(np.uint8),
        "target_aqi_daily_mean": target_daily.astype(np.float32),
        "target_aqi_daily_category": [classify_naqi_category(v) for v in target_daily]
    })
    
    # Sort deterministically
    df_targets.sort_values(by=["date", "station_id"], inplace=True)
    df_targets.reset_index(drop=True, inplace=True)
    
    # Attach target availability to metadata
    valid_op_by_station = df_targets[df_targets["target_aqi_overpass"].notna()].groupby("station_id").size().to_dict()
    valid_dy_by_station = df_targets[df_targets["target_aqi_daily_mean"].notna()].groupby("station_id").size().to_dict()
    df_meta["valid_overpass_target_days"] = df_meta["station_id"].map(valid_op_by_station).fillna(0).astype(int)
    df_meta["valid_daily_target_days"] = df_meta["station_id"].map(valid_dy_by_station).fillna(0).astype(int)
    df_meta["overpass_completeness_pct"] = round((df_meta["valid_overpass_target_days"] / 365.0) * 100.0, 2)
    df_meta["daily_completeness_pct"] = round((df_meta["valid_daily_target_days"] / 365.0) * 100.0, 2)
    
    # 6. Grid-Level Ground Observation Targets (Handling Collocated Monitors)
    # For cells that host monitoring stations on date t
    grid_target_records = []
    grouped_grid = df_targets.groupby(["date", "associated_cell_id"])
    
    for (dt, cid), group in grouped_grid:
        valid_op = group[group["target_aqi_overpass"].notna()]
        valid_dy = group[group["target_aqi_daily_mean"].notna()]
        
        # Overpass AQI: arithmetic mean across collocated monitors if both valid
        op_val = float(valid_op["target_aqi_overpass"].mean()) if len(valid_op) > 0 else np.nan
        dy_val = float(valid_dy["target_aqi_daily_mean"].mean()) if len(valid_dy) > 0 else np.nan
        
        grid_target_records.append({
            "cell_id": cid,
            "date": dt,
            "day_of_year": int(pd.Timestamp(dt).dayofyear),
            "hosting_stations_count": np.uint8(len(group)),
            "valid_overpass_monitors_count": np.uint8(len(valid_op)),
            "grid_ground_aqi_overpass": np.float32(op_val),
            "grid_ground_aqi_overpass_category": classify_naqi_category(op_val),
            "valid_daily_monitors_count": np.uint8(len(valid_dy)),
            "grid_ground_aqi_daily_mean": np.float32(dy_val),
            "grid_ground_aqi_daily_category": classify_naqi_category(dy_val),
            "station_ids_list": ";".join(group["station_id"].tolist()),
            "is_inside_nct_polygon": bool(group["is_inside_nct_polygon"].iloc[0]),
            "is_eligible_delhi_evaluation": bool(group["is_eligible_delhi_evaluation"].iloc[0])
        })
        
    df_grid_targets = pd.DataFrame(grid_target_records)
    df_grid_targets.sort_values(by=["date", "cell_id"], inplace=True)
    df_grid_targets.reset_index(drop=True, inplace=True)
    
    # 7. Coverage Summary
    df_coverage = df_meta[[
        "station_id", "station_name", "agency", "latitude", "longitude",
        "is_inside_nct_polygon", "is_eligible_delhi_evaluation", "associated_cell_id",
        "distance_to_cell_centroid_m", "total_recorded_days_2023",
        "valid_overpass_target_days", "overpass_completeness_pct",
        "valid_daily_target_days", "daily_completeness_pct"
    ]].copy()
    
    # 8. Save Products
    meta_parquet = TARGETS_DIR / "ground_stations_metadata.parquet"
    meta_csv = TARGETS_DIR / "ground_stations_metadata.csv"
    targets_parquet = TARGETS_DIR / "ground_station_targets_daily.parquet"
    grid_targets_parquet = TARGETS_DIR / "ground_grid_targets_daily.parquet"
    coverage_csv = TARGETS_DIR / "ground_targets_coverage_summary.csv"
    
    df_meta.to_parquet(meta_parquet, index=False)
    df_meta.to_csv(meta_csv, index=False)
    df_targets.to_parquet(targets_parquet, index=False, compression="snappy")
    df_grid_targets.to_parquet(grid_targets_parquet, index=False, compression="snappy")
    df_coverage.to_csv(coverage_csv, index=False)
    
    logger.info(f"Saved: {meta_parquet} ({len(df_meta)} stations)")
    logger.info(f"Saved: {targets_parquet} ({len(df_targets):,} station-days)")
    logger.info(f"Saved: {grid_targets_parquet} ({len(df_grid_targets):,} grid-days)")
    logger.info(f"Saved: {coverage_csv}")
    
    # Summary metrics
    n_delhi = df_meta["is_eligible_delhi_evaluation"].sum()
    n_valid_op_delhi = df_targets[df_targets["is_eligible_delhi_evaluation"]]["target_aqi_overpass"].notna().sum()
    n_valid_dy_delhi = df_targets[df_targets["is_eligible_delhi_evaluation"]]["target_aqi_daily_mean"].notna().sum()
    
    logger.info(f"=== Ground Target Construction Complete ===")
    logger.info(f"  Total Stations: {len(df_meta)} (38 Delhi Eligible, 1 Aya Nagar Excluded)")
    logger.info(f"  Total Station-Days: {len(df_targets):,}")
    logger.info(f"  Valid Delhi Overpass Targets (>=2 hrs): {n_valid_op_delhi:,}")
    logger.info(f"  Valid Delhi Daily Targets (>=16 hrs): {n_valid_dy_delhi:,}")
    logger.info(f"  Monitor-Hosting Grid Cells: {df_meta['associated_cell_id'].nunique()}")
    
    return df_meta, df_targets, df_grid_targets, df_coverage


if __name__ == "__main__":
    process_ground_targets()
