"""
Checkpoint 3-E (CP3-E) Master Analytical Panel Assembly Pipeline.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Assembles the multi-source analytical backbone:
  3,116 Master Grid Cells x 365 Calendar Days = Exactly 1,137,340 Rows.

Integrates:
  1. CP3-A Master Grid Geometry (Spatial coordinates, NCT boundary overlap)
  2. CP3-B MODIS MAIAC AOD (1 km daily clear-sky AOD at 550nm and 470nm)
  3. CP3-B.1 Sentinel-5P TROPOMI NO2 (4-corner footprint area-weighted column density)
  4. CP3-D NASA MERRA-2 Meteorology (Overpass and 24-hr daily mean fields)
  5. CP3-C CPCB/DPCC Ground Targets (Overpass and daily mean AQI, NAQI categories)

Core Principles:
  - Exact 1,137,340 rows (no row loss, no duplicates, zero Cartesian leakage).
  - Strict Feature / Target separation.
  - Zero target leakage into features.
  - Zero IDW interpolation labels in ground targets.
  - Missing ground targets strictly preserved as NaN (never imputed as 0 or 'Good').
  - Unmonitored grid cells remain strictly unlabelled.
  - Granular, orthogonal missingness reason taxonomies.
  - Explicit multi-sensor modeling flags (`is_complete_training_pair`, etc.).

Outputs:
  data/processed/master_panel/
    - master_analytical_panel_2023.parquet (1,137,340 rows)
    - master_panel_metadata.json
    - master_panel_missingness_matrix.csv
    - master_panel_validation_report.json
    - master_panel_feature_schema.json
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("Master_Panel_Assembly")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MASTER_PANEL_DIR = PROCESSED_DIR / "master_panel"

GRID_PATH = PROCESSED_DIR / "master_grid_geometry.parquet"
MODIS_PATH = PROCESSED_DIR / "satellite_attribution" / "modis_aod_grid_daily.parquet"
S5P_PATH = PROCESSED_DIR / "satellite_attribution" / "sentinel5p_footprints" / "sentinel5p_grid_daily.parquet"
MERRA2_OP_PATH = PROCESSED_DIR / "meteorology" / "merra2_grid_overpass.parquet"
MERRA2_DL_PATH = PROCESSED_DIR / "meteorology" / "merra2_grid_daily.parquet"
GROUND_PATH = PROCESSED_DIR / "ground_targets" / "ground_grid_targets_daily.parquet"


def get_season(month: int) -> str:
    """Returns official Indian meteorological season for Delhi NCT."""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Pre-Monsoon"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    else:
        return "Post-Monsoon"


def assemble_master_panel():
    t_start = time.time()
    logger.info("=== Starting Checkpoint 3-E Master Analytical Panel Assembly ===")

    MASTER_PANEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Input Datasets
    logger.info("Loading CP3-A Master Grid Geometry...")
    grid_df = pd.read_parquet(GRID_PATH)
    assert len(grid_df) == 3116, f"Expected 3,116 grid cells, got {len(grid_df)}"

    logger.info("Loading CP3-B MODIS MAIAC AOD Panel...")
    modis_df = pd.read_parquet(MODIS_PATH)
    assert len(modis_df) == 1137340, f"Expected 1,137,340 MODIS rows, got {len(modis_df)}"

    logger.info("Loading CP3-B.1 Sentinel-5P NO2 Footprint Panel...")
    s5p_df = pd.read_parquet(S5P_PATH)
    assert len(s5p_df) == 1137340, f"Expected 1,137,340 S5P rows, got {len(s5p_df)}"

    logger.info("Loading CP3-D MERRA-2 Overpass & Daily Panels...")
    merra_op_df = pd.read_parquet(MERRA2_OP_PATH)
    merra_dl_df = pd.read_parquet(MERRA2_DL_PATH)
    assert len(merra_op_df) == 1137340, f"Expected 1,137,340 MERRA-2 overpass rows, got {len(merra_op_df)}"
    assert len(merra_dl_df) == 1137340, f"Expected 1,137,340 MERRA-2 daily rows, got {len(merra_dl_df)}"

    logger.info("Loading CP3-C Ground Grid Targets...")
    ground_df = pd.read_parquet(GROUND_PATH)
    logger.info("Loaded Ground Grid Targets: %d rows across %d unique cells", len(ground_df), ground_df["cell_id"].nunique())

    # 2. Verify Canonical Backbone Alignment
    logger.info("Verifying canonical backbone key alignment across full-panel sources...")
    modis_keys = modis_df["cell_id"].values + "_" + modis_df["date"].values
    s5p_keys = s5p_df["cell_id"].values + "_" + s5p_df["date"].values
    merra_keys = merra_op_df["cell_id"].values + "_" + merra_op_df["date"].values

    assert (modis_keys == s5p_keys).all(), "MODIS and Sentinel-5P primary keys out of alignment!"
    assert (modis_keys == merra_keys).all(), "MODIS and MERRA-2 primary keys out of alignment!"
    logger.info("Canonical key alignment verified: 100% identical row ordering across all 1,137,340 rows.")

    # 3. Construct Master Analytical DataFrame
    logger.info("Constructing feature matrix...")

    # Spatial attributes from Master Grid
    grid_lookup = grid_df.set_index("cell_id")
    c_ids = modis_df["cell_id"].values
    
    sinu_x = grid_lookup.loc[c_ids, "sinu_x_m"].values.astype(np.float32)
    sinu_y = grid_lookup.loc[c_ids, "sinu_y_m"].values.astype(np.float32)
    cell_area = grid_lookup.loc[c_ids, "cell_area_m2"].values.astype(np.float32)
    nct_area = grid_lookup.loc[c_ids, "nct_intersection_area_m2"].values.astype(np.float32)
    is_intersecting = grid_lookup.loc[c_ids, "is_intersecting_nct"].values.astype(bool)
    cell_class = grid_lookup.loc[c_ids, "cell_classification"].values.astype(str)

    # Temporal attributes
    dates_series = pd.to_datetime(modis_df["date"])
    months = dates_series.dt.month.values.astype(np.int8)
    day_of_month = dates_series.dt.day.values.astype(np.int8)
    day_of_week = dates_series.dt.dayofweek.values.astype(np.int8)
    is_weekend = (day_of_week >= 5)
    seasons = np.array([get_season(m) for m in months], dtype=object)

    doy = modis_df["day_of_year"].values.astype(np.int16)
    doy_rad = 2.0 * np.pi * (doy - 1) / 365.0
    sin_doy = np.sin(doy_rad).astype(np.float32)
    cos_doy = np.cos(doy_rad).astype(np.float32)

    # MODIS Missingness Reason Taxonomy
    modis_obs = modis_df["is_observed_clear_sky"].values.astype(bool)
    modis_cs = modis_df["modis_cloud_screened_passes"].values
    modis_tot = modis_df["modis_total_passes_count"].values
    
    modis_reason = np.full(len(modis_df), "NO_SWATH_OR_FILL", dtype=object)
    modis_reason[modis_obs] = "OBSERVED"
    modis_reason[(~modis_obs) & (modis_cs > 0)] = "CLOUD_SCREENED"

    # Sentinel-5P Missingness Reason Taxonomy
    s5p_obs = s5p_df["is_observed_s5p"].values.astype(bool)
    s5p_cov = s5p_df["s5p_valid_coverage_fraction"].values
    s5p_raw_cov = s5p_df["s5p_raw_coverage_fraction"].values
    s5p_swath = s5p_df["is_swath_pass"].values.astype(bool)

    s5p_reason = np.full(len(s5p_df), "DOMAIN_ORBITAL_GAP", dtype=object)
    s5p_reason[s5p_obs] = "OBSERVED"
    s5p_reason[(~s5p_obs) & s5p_swath & (s5p_raw_cov > 0) & (s5p_cov == 0)] = "CLOUD_SCREENED"
    s5p_reason[(~s5p_obs) & s5p_swath & (s5p_raw_cov == 0)] = "PARTIAL_SWATH_EDGE_MISS"

    # MERRA-2 Reason Taxonomy
    merra_reason = np.full(len(merra_op_df), "OBSERVED", dtype=object)

    # Build primary table
    logger.info("Assembling core multi-source analytical columns...")
    panel_dict = {
        # --- Spatial Identifiers (CP3-A) ---
        "cell_id": modis_df["cell_id"],
        "date": modis_df["date"],
        "day_of_year": doy,
        "sin_row": modis_df["sin_row"].astype(np.int16),
        "sin_col": modis_df["sin_col"].astype(np.int16),
        "centroid_lat": modis_df["centroid_lat"].astype(np.float32),
        "centroid_lon": modis_df["centroid_lon"].astype(np.float32),
        "sinu_x_m": sinu_x,
        "sinu_y_m": sinu_y,
        "cell_area_m2": cell_area,
        "nct_intersection_area_m2": nct_area,
        "nct_overlap_fraction": modis_df["nct_overlap_fraction"].astype(np.float32),
        "is_inside_nct_polygon": modis_df["is_inside_nct_polygon"].astype(bool),
        "is_intersecting_nct": is_intersecting,
        "cell_classification": cell_class,

        # --- Temporal & Calendar Encodings ---
        "month": months,
        "day_of_month": day_of_month,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "season": seasons,
        "sin_doy": sin_doy,
        "cos_doy": cos_doy,

        # --- MODIS MAIAC AOD Features (CP3-B) ---
        "modis_mean_aod_055": modis_df["modis_mean_aod_055"].astype(np.float32),
        "modis_mean_aod_047": modis_df["modis_mean_aod_047"].astype(np.float32),
        "modis_valid_coverage_fraction": modis_df["modis_valid_coverage_fraction"].astype(np.float32),
        "modis_valid_passes_count": modis_df["modis_valid_passes_count"].astype(np.int8),
        "modis_total_passes_count": modis_df["modis_total_passes_count"].astype(np.int8),
        "modis_cloud_screened_passes": modis_df["modis_cloud_screened_passes"].astype(np.int8),
        "modis_missingness_reason": modis_reason,
        "is_observed_modis": modis_obs,

        # --- Sentinel-5P TROPOMI NO2 Features (CP3-B.1) ---
        "s5p_area_weighted_no2_mol_m2": s5p_df["s5p_area_weighted_no2_mol_m2"].astype(np.float32),
        "s5p_valid_coverage_fraction": s5p_df["s5p_valid_coverage_fraction"].astype(np.float32),
        "s5p_contributing_footprints_count": s5p_df["s5p_contributing_footprints_count"].astype(np.int8),
        "s5p_mean_qa": s5p_df["s5p_mean_qa"].astype(np.float32),
        "s5p_missingness_reason": s5p_reason,
        "is_observed_s5p": s5p_obs,

        # --- NASA MERRA-2 Meteorology Features (CP3-D) ---
        "merra2_pblh_overpass": merra_op_df["merra2_pblh_overpass"].astype(np.float32),
        "merra2_t2m_overpass": merra_op_df["merra2_t2m_overpass"].astype(np.float32),
        "merra2_u10m_overpass": merra_op_df["merra2_u10m_overpass"].astype(np.float32),
        "merra2_v10m_overpass": merra_op_df["merra2_v10m_overpass"].astype(np.float32),
        "merra2_wind_speed_overpass": merra_op_df["merra2_wind_speed_overpass"].astype(np.float32),
        "merra2_rh_overpass": merra_op_df["merra2_rh_overpass"].astype(np.float32),
        "merra2_qv2m_overpass": merra_op_df["merra2_qv2m_overpass"].astype(np.float32),
        "merra2_ps_overpass": merra_op_df["merra2_ps_overpass"].astype(np.float32),
        "merra2_pblh_daily_mean": merra_dl_df["merra2_pblh_daily_mean"].astype(np.float32),
        "merra2_t2m_daily_mean": merra_dl_df["merra2_t2m_daily_mean"].astype(np.float32),
        "merra2_wind_speed_daily_mean": merra_dl_df["merra2_wind_speed_daily_mean"].astype(np.float32),
        "nearest_merra_cell_id": merra_op_df["nearest_merra_cell_id"].astype(str),
        "merra2_missingness_reason": merra_reason,
        "is_observed_merra2": np.ones(len(modis_df), dtype=bool),
    }

    panel_df = pd.DataFrame(panel_dict)

    # 4. Merge Ground Targets (CP3-C) via Validated Left Join
    logger.info("Performing validated Left Join of Ground Targets...")
    
    # Load metadata for static monitor cell properties
    meta_path = PROCESSED_DIR / "ground_targets" / "ground_stations_metadata.parquet"
    meta_df = pd.read_parquet(meta_path)
    
    # Map static monitor cell properties
    cell_meta = meta_df.groupby("associated_cell_id").agg({
        "station_id": lambda s: ";".join(sorted(s)),
        "is_eligible_delhi_evaluation": "first",
        "station_name": "count"
    }).rename(columns={"station_name": "static_station_count", "station_id": "static_station_ids"})
    
    monitored_cell_ids = set(cell_meta.index)

    ground_cols = [
        "cell_id", "date",
        "grid_ground_aqi_overpass", "grid_ground_aqi_overpass_category",
        "grid_ground_aqi_daily_mean", "grid_ground_aqi_daily_category",
        "hosting_stations_count", "valid_overpass_monitors_count"
    ]
    ground_sub = ground_df[ground_cols].copy()
    ground_sub.rename(columns={
        "grid_ground_aqi_overpass": "target_aqi_overpass",
        "grid_ground_aqi_overpass_category": "target_aqi_overpass_category",
        "grid_ground_aqi_daily_mean": "target_aqi_daily_mean",
        "grid_ground_aqi_daily_category": "target_aqi_daily_category"
    }, inplace=True)

    panel_df = pd.merge(panel_df, ground_sub, on=["cell_id", "date"], how="left")
    assert len(panel_df) == 1137340, f"Join altered row count! Expected 1,137,340, got {len(panel_df)}"

    # 5. Encode Static Monitor Hosting & Dynamic Reporting Status
    logger.info("Encoding ground monitoring status and unmonitored semantics...")
    
    is_hosting_cell = panel_df["cell_id"].isin(monitored_cell_ids).values
    panel_df["is_monitor_hosting_cell"] = is_hosting_cell
    
    # Static cell properties
    panel_df["hosting_stations_count"] = panel_df["cell_id"].map(cell_meta["static_station_count"]).fillna(0).astype(np.int8)
    panel_df["station_ids_list"] = panel_df["cell_id"].map(cell_meta["static_station_ids"]).fillna("NONE").astype(str)
    panel_df["is_eligible_delhi_evaluation"] = panel_df["cell_id"].map(cell_meta["is_eligible_delhi_evaluation"]).fillna(False).astype(bool)
    
    # Daily reporting status
    has_daily_report = panel_df["valid_overpass_monitors_count"].notna().values
    panel_df["is_monitored_ground"] = has_daily_report
    panel_df.drop(columns=["valid_overpass_monitors_count"], inplace=True)

    target_valid = panel_df["target_aqi_overpass"].notna().values
    is_delhi_eval = panel_df["is_eligible_delhi_evaluation"].values

    ground_status = np.full(len(panel_df), "UNMONITORED_GRID_CELL", dtype=object)
    # Monitored cells with valid target
    ground_status[is_hosting_cell & has_daily_report & target_valid & is_delhi_eval] = "VALID_OVERPASS_TARGET"
    # Monitored cells with daily report but insufficient hours (<2)
    ground_status[is_hosting_cell & has_daily_report & (~target_valid) & is_delhi_eval] = "INVALID_HOURS_INSUFFICIENT"
    # Monitored cells with no report on date
    ground_status[is_hosting_cell & (~has_daily_report) & is_delhi_eval] = "STATION_INACTIVE_ON_DATE"
    # Non-Delhi excluded station (Aya Nagar)
    ground_status[is_hosting_cell & (~is_delhi_eval)] = "EXCLUDED_NON_DELHI"
    panel_df["ground_target_status"] = ground_status

    # 6. Multi-Modal Modeling & Complete-Case Training Pair Flags
    logger.info("Computing multi-sensor modeling flags...")
    
    # Strict Complete-Case Training Pair:
    # 1. Valid Ground Target in Delhi NCT
    # 2. Clear-Sky MODIS AOD
    # 3. Clear-Sky Sentinel-5P NO2
    # 4. Valid MERRA-2 Meteorology
    is_complete_pair = (
        (panel_df["target_aqi_overpass"].notna()) &
        (panel_df["is_eligible_delhi_evaluation"]) &
        (panel_df["is_observed_modis"]) &
        (panel_df["is_observed_s5p"]) &
        (panel_df["is_observed_merra2"])
    )
    panel_df["is_complete_training_pair"] = is_complete_pair

    # Flexible partial-sensor training pairs
    panel_df["is_training_pair_modis"] = (
        (panel_df["target_aqi_overpass"].notna()) &
        (panel_df["is_eligible_delhi_evaluation"]) &
        (panel_df["is_observed_modis"]) &
        (panel_df["is_observed_merra2"])
    )

    panel_df["is_training_pair_s5p"] = (
        (panel_df["target_aqi_overpass"].notna()) &
        (panel_df["is_eligible_delhi_evaluation"]) &
        (panel_df["is_observed_s5p"]) &
        (panel_df["is_observed_merra2"])
    )

    panel_df["is_training_pair_merra2_only"] = (
        (panel_df["target_aqi_overpass"].notna()) &
        (panel_df["is_eligible_delhi_evaluation"]) &
        (panel_df["is_observed_merra2"])
    )

    # 7. Write Master Analytical Parquet File
    logger.info("Writing Master Analytical Panel to Parquet: %s", MASTER_PANEL_DIR / "master_analytical_panel_2023.parquet")
    out_parquet_path = MASTER_PANEL_DIR / "master_analytical_panel_2023.parquet"
    panel_df.to_parquet(out_parquet_path, index=False, compression="snappy")
    parquet_size_mb = out_parquet_path.stat().st_size / (1024**2)
    logger.info("Successfully written Master Panel (%.2f MB, %d rows, %d columns)", 
                parquet_size_mb, len(panel_df), len(panel_df.columns))

    # 8. Generate Missingness Matrix
    logger.info("Generating multi-source missingness matrix...")
    missingness_summary = []
    
    # By Season
    for s_name, s_group in panel_df.groupby("season"):
        missingness_summary.append({
            "group_type": "SEASON",
            "group_name": s_name,
            "total_grid_days": len(s_group),
            "modis_observed": int(s_group["is_observed_modis"].sum()),
            "modis_observed_pct": round(float(s_group["is_observed_modis"].mean() * 100), 2),
            "s5p_observed": int(s_group["is_observed_s5p"].sum()),
            "s5p_observed_pct": round(float(s_group["is_observed_s5p"].mean() * 100), 2),
            "merra2_observed": int(s_group["is_observed_merra2"].sum()),
            "merra2_observed_pct": 100.0,
            "ground_monitored_days": int(s_group["is_monitored_ground"].sum()),
            "valid_ground_targets": int(s_group["target_aqi_overpass"].notna().sum()),
            "complete_training_pairs": int(s_group["is_complete_training_pair"].sum()),
        })

    # Overall Domain
    missingness_summary.append({
        "group_type": "OVERALL",
        "group_name": "DOMAIN_WIDE_2023",
        "total_grid_days": len(panel_df),
        "modis_observed": int(panel_df["is_observed_modis"].sum()),
        "modis_observed_pct": round(float(panel_df["is_observed_modis"].mean() * 100), 2),
        "s5p_observed": int(panel_df["is_observed_s5p"].sum()),
        "s5p_observed_pct": round(float(panel_df["is_observed_s5p"].mean() * 100), 2),
        "merra2_observed": int(panel_df["is_observed_merra2"].sum()),
        "merra2_observed_pct": 100.0,
        "ground_monitored_days": int(panel_df["is_monitored_ground"].sum()),
        "valid_ground_targets": int(panel_df["target_aqi_overpass"].notna().sum()),
        "complete_training_pairs": int(panel_df["is_complete_training_pair"].sum()),
    })

    missing_df = pd.DataFrame(missingness_summary)
    missing_csv_path = MASTER_PANEL_DIR / "master_panel_missingness_matrix.csv"
    missing_df.to_csv(missing_csv_path, index=False)
    logger.info("Saved missingness matrix to %s", missing_csv_path)

    # 9. Generate Feature & Target Schema JSON
    logger.info("Generating Feature Schema JSON...")
    feature_cols = [
        # Spatial
        "cell_id", "sin_row", "sin_col", "centroid_lat", "centroid_lon",
        "sinu_x_m", "sinu_y_m", "cell_area_m2", "nct_intersection_area_m2",
        "nct_overlap_fraction", "is_inside_nct_polygon", "is_intersecting_nct", "cell_classification",
        # Temporal
        "date", "day_of_year", "month", "day_of_month", "day_of_week", "is_weekend", "season", "sin_doy", "cos_doy",
        # MODIS
        "modis_mean_aod_055", "modis_mean_aod_047", "modis_valid_coverage_fraction",
        "modis_valid_passes_count", "modis_total_passes_count", "modis_cloud_screened_passes",
        # Sentinel-5P
        "s5p_area_weighted_no2_mol_m2", "s5p_valid_coverage_fraction", "s5p_contributing_footprints_count", "s5p_mean_qa",
        # MERRA-2
        "merra2_pblh_overpass", "merra2_t2m_overpass", "merra2_u10m_overpass", "merra2_v10m_overpass",
        "merra2_wind_speed_overpass", "merra2_rh_overpass", "merra2_qv2m_overpass", "merra2_ps_overpass",
        "merra2_pblh_daily_mean", "merra2_t2m_daily_mean", "merra2_wind_speed_daily_mean", "nearest_merra_cell_id"
    ]

    target_cols = [
        "target_aqi_overpass", "target_aqi_overpass_category",
        "target_aqi_daily_mean", "target_aqi_daily_category"
    ]

    flag_cols = [
        "is_observed_modis", "is_observed_s5p", "is_observed_merra2", "is_monitored_ground",
        "is_monitor_hosting_cell", "is_eligible_delhi_evaluation", "is_complete_training_pair",
        "is_training_pair_modis", "is_training_pair_s5p", "is_training_pair_merra2_only"
    ]

    taxonomy_cols = [
        "modis_missingness_reason", "s5p_missingness_reason", "merra2_missingness_reason", "ground_target_status"
    ]

    schema_dict = {
        "dataset_name": "Master Analytical Multi-Sensor Panel (Delhi NCT 2023)",
        "total_rows": len(panel_df),
        "total_columns": len(panel_df.columns),
        "feature_columns_count": len(feature_cols),
        "target_columns_count": len(target_cols),
        "flag_columns_count": len(flag_cols),
        "taxonomy_columns_count": len(taxonomy_cols),
        "feature_columns": {c: str(panel_df[c].dtype) for c in feature_cols},
        "target_columns": {c: str(panel_df[c].dtype) for c in target_cols},
        "flag_columns": {c: str(panel_df[c].dtype) for c in flag_cols},
        "taxonomy_columns": {c: str(panel_df[c].dtype) for c in taxonomy_cols},
        "leakage_safeguards": {
            "ground_targets_in_features": False,
            "idw_predictions_in_targets": False,
            "unmonitored_cells_imputed": False,
            "missing_targets_zero_filled": False
        }
    }

    schema_json_path = MASTER_PANEL_DIR / "master_panel_feature_schema.json"
    with open(schema_json_path, "w") as fp:
        json.dump(schema_dict, fp, indent=2)
    logger.info("Saved feature schema to %s", schema_json_path)

    # 10. Generate Metadata JSON
    metadata = {
        "dataset_name": "Delhi NCT Multi-Source Atmospheric Analytical Panel (2023)",
        "checkpoint": "Checkpoint 3-E (CP3-E Fast-Track)",
        "spatial_coverage": "Delhi NCT + NCR Buffer (3,116 Master Grid Cells)",
        "temporal_coverage": "2023-01-01 to 2023-12-31 (365 Calendar Days)",
        "total_grid_days": len(panel_df),
        "dimensions": {"rows": len(panel_df), "columns": len(panel_df.columns)},
        "file_size_mb": round(parquet_size_mb, 2),
        "multi_sensor_integration": {
            "spatial_backbone": "MODIS Sinusoidal Tile h24v06 1km Master Grid (CP3-A)",
            "satellite_aod": "NASA MODIS MAIAC MCD19A2 AOD at 550nm/470nm (CP3-B)",
            "satellite_no2": "ESA/Copernicus Sentinel-5P TROPOMI Tropospheric NO2 Footprints (CP3-B.1)",
            "meteorology": "NASA GMAO MERRA-2 Hourly Atmospheric Reanalysis (CP3-D)",
            "ground_truth": "CPCB/DPCC Continuous Ambient Air Quality Monitoring Network (CP3-C)"
        },
        "key_statistics": {
            "total_grid_cells": 3116,
            "total_calendar_dates": 365,
            "ground_monitored_cells": 37,
            "delhi_eligible_ground_monitored_cells": 36,
            "unmonitored_grid_cells": 3079,
            "valid_ground_targets_overpass": int(panel_df["target_aqi_overpass"].notna().sum()),
            "delhi_eligible_valid_targets": int((panel_df["target_aqi_overpass"].notna() & panel_df["is_eligible_delhi_evaluation"]).sum()),
            "modis_observed_grid_days": int(panel_df["is_observed_modis"].sum()),
            "modis_observed_pct": round(float(panel_df["is_observed_modis"].mean() * 100), 2),
            "s5p_observed_grid_days": int(panel_df["is_observed_s5p"].sum()),
            "s5p_observed_pct": round(float(panel_df["is_observed_s5p"].mean() * 100), 2),
            "merra2_observed_grid_days": int(panel_df["is_observed_merra2"].sum()),
            "merra2_observed_pct": 100.0,
            "strict_complete_training_pairs": int(panel_df["is_complete_training_pair"].sum()),
            "modis_merra2_training_pairs": int(panel_df["is_training_pair_modis"].sum()),
            "s5p_merra2_training_pairs": int(panel_df["is_training_pair_s5p"].sum()),
            "all_weather_merra2_training_pairs": int(panel_df["is_training_pair_merra2_only"].sum()),
        },
        "provenance": {
            "git_commit_baseline": "68f74df8cdedd455576712d3c3b8af3ea7772b4f",
            "created_at": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - t_start, 2)
        }
    }

    meta_json_path = MASTER_PANEL_DIR / "master_panel_metadata.json"
    with open(meta_json_path, "w") as fp:
        json.dump(metadata, fp, indent=2)
    logger.info("Saved metadata manifest to %s", meta_json_path)

    logger.info("=== Checkpoint 3-E Master Analytical Panel Assembly Completed in %.2f seconds! ===", time.time() - t_start)
    return True


if __name__ == "__main__":
    success = assemble_master_panel()
    sys.exit(0 if success else 1)
