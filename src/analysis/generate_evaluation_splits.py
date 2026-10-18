"""
CP3-F Evaluation Population & Spatial/Temporal Split Generation Pipeline.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Generates:
1. Evaluation Population Manifest (38 Delhi physical stations, 12,203 valid targets).
2. Protocol A: Station-Grouped 5-Fold Cross-Validation (Collocation-safe).
3. Protocol B: Geographic Spatial Block Evaluation (5 contiguous regional zones).
4. Protocol C: Buffered Spatial Holdout (5 km and 10 km exclusion buffers in metric Sinusoidal CRS).
5. Protocol D: Temporal Out-of-Time Seasonal Holdouts (4 seasons of 2023).

All distance calculations use projected metric coordinates (sin_x, sin_y).
Zero unmonitored grid cells are admitted into ground truth evaluation.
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("CP3F_Splits")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVAL_DIR = PROCESSED_DIR / "evaluation"
GROUND_DIR = PROCESSED_DIR / "ground_targets"

STATION_TARGETS_PATH = GROUND_DIR / "ground_station_targets_daily.parquet"
GRID_TARGETS_PATH = GROUND_DIR / "ground_grid_targets_daily.parquet"
META_PATH = GROUND_DIR / "ground_stations_metadata.parquet"
MASTER_GRID_PATH = PROCESSED_DIR / "master_grid_geometry.parquet"


def assign_geographic_block(lat: float, lon: float, sin_x: float, sin_y: float) -> str:
    """
    Assigns each physical station to one of 5 contiguous geographic zones in Delhi NCT.
    Defined by explicit geographic and metric boundaries:
      - North: Latitude >= 28.705 N (Rohini, Alipur, Bawana, Narela, Jahangirpuri, DTU, Burari, Sonia Vihar)
      - East: Longitude >= 77.270 E, Lat < 28.705 N (Trans-Yamuna: Anand Vihar, IHBAS, Patparganj, Vivek Vihar)
      - West: Longitude <= 77.135 E, Lat < 28.705 N (Dwarka Sec 8, NSIT Dwarka, Najafgarh, Mundka, IGI T3, Punjabi Bagh)
      - South: Latitude <= 28.575 N, Longitude > 77.135 E, Lat < 28.575 N (Nehru Nagar, Okhla, Karni Singh, Siri Fort, Aurobindo, RK Puram, CRRI)
      - Central: Core urban interior between North, East, South, and West.
    """
    if lat >= 28.705:
        return "Block_North"
    elif lon >= 77.270:
        return "Block_East"
    elif lon <= 77.135:
        return "Block_West"
    elif lat <= 28.575:
        return "Block_South"
    else:
        return "Block_Central"


def generate_evaluation_population():
    logger.info("Generating evaluation population manifest...")
    meta_df = pd.read_parquet(META_PATH)
    st_targets_df = pd.read_parquet(STATION_TARGETS_PATH)
    grid_targets_df = pd.read_parquet(GRID_TARGETS_PATH)
    
    delhi_meta = meta_df[meta_df["is_eligible_delhi_evaluation"]].copy().sort_values("station_id")
    n_delhi_stations = len(delhi_meta)
    logger.info("Total Delhi eligible physical stations: %d", n_delhi_stations)
    assert n_delhi_stations == 38, f"Expected 38 stations, got {n_delhi_stations}"
    
    # Filter valid station-day overpass targets (Delhi eligible)
    st_eval = st_targets_df[
        st_targets_df["is_eligible_delhi_evaluation"] & 
        st_targets_df["target_aqi_overpass"].notna()
    ].copy()
    
    logger.info("Valid Delhi overpass station-days: %d", len(st_eval))
    assert len(st_eval) == 12203, f"Expected 12,203 station-days, got {len(st_eval)}"
    
    # Add metric projected coordinates and geographic block to station eval
    delhi_meta["geo_block"] = delhi_meta.apply(
        lambda r: assign_geographic_block(r["latitude"], r["longitude"], r["sin_x"], r["sin_y"]), axis=1
    )
    st_coord_map = delhi_meta.set_index("station_id")[["sin_x", "sin_y", "latitude", "longitude", "associated_cell_id", "geo_block"]].to_dict("index")
    
    st_eval["sin_x"] = st_eval["station_id"].map(lambda sid: st_coord_map[sid]["sin_x"]).astype(np.float32)
    st_eval["sin_y"] = st_eval["station_id"].map(lambda sid: st_coord_map[sid]["sin_y"]).astype(np.float32)
    st_eval["geo_block"] = st_eval["station_id"].map(lambda sid: st_coord_map[sid]["geo_block"])
    
    # Save Evaluation Population Manifest
    manifest_path = EVAL_DIR / "evaluation_population_manifest.parquet"
    st_eval.to_parquet(manifest_path, index=False)
    logger.info("Saved evaluation population manifest to %s (%d rows)", manifest_path, len(st_eval))
    
    return delhi_meta, st_eval


def generate_station_grouped_splits(delhi_meta: pd.DataFrame, st_eval: pd.DataFrame):
    """
    Protocol A: Station-Grouped 5-Fold Cross-Validation.
    Stations partitioned into 5 folds.
    Collocated stations (Lodhi Road pair, Pusa pair) are placed into the SAME fold
    to eliminate collocation distance=0 leakage.
    """
    logger.info("Generating Protocol A: Station-Grouped 5-Fold CV...")
    
    # Unique physical locations (36 locations across 38 stations)
    cell_to_stations = delhi_meta.groupby("associated_cell_id")["station_id"].apply(list).to_dict()
    unique_cells = sorted(list(cell_to_stations.keys()))
    assert len(unique_cells) == 36, f"Expected 36 unique cells, got {len(unique_cells)}"
    
    # Deterministic assignment using fixed seed
    np.random.seed(42)
    shuffled_cells = np.random.permutation(unique_cells)
    
    # Partition 36 cells into 5 folds: sizes [8, 7, 7, 7, 7]
    cell_folds = np.array_split(shuffled_cells, 5)
    
    station_to_fold = {}
    for fold_idx, cells in enumerate(cell_folds):
        for c in cells:
            for sid in cell_to_stations[c]:
                station_to_fold[sid] = fold_idx
                
    st_eval_splits = st_eval.copy()
    st_eval_splits["fold"] = st_eval_splits["station_id"].map(station_to_fold).astype(np.int8)
    
    # Summary of folds
    fold_summary = []
    for f in range(5):
        test_sub = st_eval_splits[st_eval_splits["fold"] == f]
        train_sub = st_eval_splits[st_eval_splits["fold"] != f]
        test_stations = sorted(test_sub["station_id"].unique().tolist())
        train_stations = sorted(train_sub["station_id"].unique().tolist())
        
        # Check no overlap
        assert len(set(test_stations).intersection(set(train_stations))) == 0
        
        fold_summary.append({
            "fold": f,
            "test_stations_count": len(test_stations),
            "train_stations_count": len(train_stations),
            "test_samples": len(test_sub),
            "train_samples": len(train_sub),
            "test_stations": test_stations,
            "class_distribution": test_sub["target_aqi_overpass_category"].value_counts().to_dict()
        })
        logger.info("  Fold %d: %d test stations, %d test samples", f, len(test_stations), len(test_sub))
        
    out_path = EVAL_DIR / "station_grouped_splits.parquet"
    st_eval_splits.to_parquet(out_path, index=False)
    logger.info("Saved station-grouped splits to %s", out_path)
    
    return st_eval_splits, fold_summary


def generate_spatial_block_splits(delhi_meta: pd.DataFrame, st_eval: pd.DataFrame):
    """
    Protocol B: Geographic Spatial Block Evaluation.
    Holds out entire contiguous geographic blocks together (North, Central, East, South, West).
    """
    logger.info("Generating Protocol B: Geographic Spatial Block Splits...")
    
    delhi_meta = delhi_meta.copy()
    delhi_meta["geo_block"] = delhi_meta.apply(
        lambda r: assign_geographic_block(r["latitude"], r["longitude"], r["sin_x"], r["sin_y"]), axis=1
    )
    
    station_to_block = delhi_meta.set_index("station_id")["geo_block"].to_dict()
    
    block_splits = st_eval.copy()
    block_splits["geo_block"] = block_splits["station_id"].map(station_to_block)
    
    unique_blocks = sorted(delhi_meta["geo_block"].unique().tolist())
    logger.info("Geographic blocks found: %s", unique_blocks)
    
    block_summary = []
    for b_idx, block_name in enumerate(unique_blocks):
        test_sub = block_splits[block_splits["geo_block"] == block_name]
        train_sub = block_splits[block_splits["geo_block"] != block_name]
        test_stations = sorted(test_sub["station_id"].unique().tolist())
        train_stations = sorted(train_sub["station_id"].unique().tolist())
        
        # Verify strict separation
        assert len(set(test_stations).intersection(set(train_stations))) == 0
        
        block_summary.append({
            "block_id": b_idx,
            "block_name": block_name,
            "test_stations_count": len(test_stations),
            "train_stations_count": len(train_stations),
            "test_samples": len(test_sub),
            "train_samples": len(train_sub),
            "test_stations": test_stations,
            "class_distribution": test_sub["target_aqi_overpass_category"].value_counts().to_dict()
        })
        logger.info("  Block %s: %d test stations, %d test samples", block_name, len(test_stations), len(test_sub))
        
    out_path = EVAL_DIR / "spatial_block_splits.parquet"
    block_splits.to_parquet(out_path, index=False)
    logger.info("Saved spatial block splits to %s", out_path)
    
    return block_splits, block_summary


def compute_pairwise_station_distances(delhi_meta: pd.DataFrame):
    """Computes pairwise Euclidean distance matrix in projected meters."""
    st_ids = delhi_meta["station_id"].tolist()
    coords = delhi_meta[["sin_x", "sin_y"]].values
    n = len(st_ids)
    dist_mat = {}
    for i in range(n):
        for j in range(n):
            d_m = float(np.sqrt((coords[i, 0] - coords[j, 0])**2 + (coords[i, 1] - coords[j, 1])**2))
            dist_mat[(st_ids[i], st_ids[j])] = d_m
    return dist_mat


def generate_buffered_holdout_splits(delhi_meta: pd.DataFrame, st_eval: pd.DataFrame, block_splits: pd.DataFrame):
    """
    Protocol C: Buffered Spatial Holdout (5 km and 10 km).
    Holds out geographic blocks, and excludes training observations located within
    buffer distance (5,000m and 10,000m) from ANY test station in the held-out block.
    """
    logger.info("Generating Protocol C: Buffered Spatial Holdouts (5 km & 10 km)...")
    dist_mat = compute_pairwise_station_distances(delhi_meta)
    
    unique_blocks = sorted(delhi_meta["geo_block"].unique().tolist())
    buffer_records = []
    buffer_summary = []
    
    for buf_km in [5.0, 10.0]:
        buf_m = buf_km * 1000.0
        logger.info("Processing Buffer Distance: %.1f km (%d m)...", buf_km, int(buf_m))
        
        for b_name in unique_blocks:
            test_st_ids = delhi_meta[delhi_meta["geo_block"] == b_name]["station_id"].tolist()
            candidate_train_ids = delhi_meta[delhi_meta["geo_block"] != b_name]["station_id"].tolist()
            
            # Find candidate stations within buffer
            excluded_train_ids = set()
            retained_train_ids = set()
            
            for tr_id in candidate_train_ids:
                min_d = min(dist_mat[(tr_id, te_id)] for te_id in test_st_ids)
                if min_d <= buf_m:
                    excluded_train_ids.add(tr_id)
                else:
                    retained_train_ids.add(tr_id)
                    
            test_samples = st_eval[st_eval["station_id"].isin(test_st_ids)]
            retained_train_samples = st_eval[st_eval["station_id"].isin(retained_train_ids)]
            excluded_train_samples = st_eval[st_eval["station_id"].isin(excluded_train_ids)]
            
            # Actual minimum distance between retained training stations and test stations
            if len(retained_train_ids) > 0:
                actual_min_dist_m = min(dist_mat[(tr_id, te_id)] for tr_id in retained_train_ids for te_id in test_st_ids)
            else:
                actual_min_dist_m = float("inf")
                
            buffer_summary.append({
                "buffer_km": buf_km,
                "heldout_block": b_name,
                "test_stations_count": len(test_st_ids),
                "retained_train_stations_count": len(retained_train_ids),
                "excluded_train_stations_count": len(excluded_train_ids),
                "test_samples_count": len(test_samples),
                "retained_train_samples_count": len(retained_train_samples),
                "excluded_train_samples_count": len(excluded_train_samples),
                "actual_min_train_test_dist_km": round(actual_min_dist_m / 1000.0, 2),
                "buffer_enforced_strictly": bool(actual_min_dist_m > buf_m)
            })
            
            logger.info("  Block %s | Buffer %.0fkm: %d test, %d retained train, %d excluded train (min dist: %.2f km)",
                        b_name, buf_km, len(test_st_ids), len(retained_train_ids), len(excluded_train_ids), actual_min_dist_m / 1000.0)
            
            # Store split mask for each observation
            for _, r in st_eval.iterrows():
                sid = r["station_id"]
                if sid in test_st_ids:
                    split_role = "TEST"
                elif sid in retained_train_ids:
                    split_role = "TRAIN_RETAINED"
                else:
                    split_role = "TRAIN_EXCLUDED_BUFFER"
                    
                buffer_records.append({
                    "station_id": sid,
                    "date": r["date"],
                    "buffer_km": buf_km,
                    "heldout_block": b_name,
                    "split_role": split_role,
                    "target_aqi_overpass": r["target_aqi_overpass"]
                })
                
    buf_df = pd.DataFrame(buffer_records)
    out_path = EVAL_DIR / "buffered_holdout_splits.parquet"
    buf_df.to_parquet(out_path, index=False)
    logger.info("Saved buffered holdout splits to %s", out_path)
    
    return buf_df, buffer_summary


def generate_temporal_seasonal_splits(st_eval: pd.DataFrame):
    """
    Protocol D: Temporal Out-of-Time Seasonal Holdouts.
    Four seasonal test periods of 2023:
      - Winter: Jan 1 - Feb 28 (59 days)
      - Pre-Monsoon: Mar 1 - May 31 (92 days)
      - Monsoon: Jun 1 - Sep 30 (122 days)
      - Post-Monsoon: Oct 1 - Dec 31 (92 days)
    """
    logger.info("Generating Protocol D: Temporal Seasonal Holdouts...")
    
    seasons_dict = {
        "Winter": ("2023-01-01", "2023-02-28"),
        "Pre-Monsoon": ("2023-03-01", "2023-05-31"),
        "Monsoon": ("2023-06-01", "2023-09-30"),
        "Post-Monsoon": ("2023-10-01", "2023-12-31")
    }
    
    st_eval_temp = st_eval.copy()
    
    def assign_season(dt_str):
        if dt_str <= "2023-02-28":
            return "Winter"
        elif dt_str <= "2023-05-31":
            return "Pre-Monsoon"
        elif dt_str <= "2023-09-30":
            return "Monsoon"
        else:
            return "Post-Monsoon"
            
    st_eval_temp["season"] = st_eval_temp["date"].map(assign_season)
    
    temporal_summary = []
    for s_name, (start_d, end_d) in seasons_dict.items():
        test_sub = st_eval_temp[st_eval_temp["season"] == s_name]
        train_sub = st_eval_temp[st_eval_temp["season"] != s_name]
        
        # Verify strict date boundary non-overlap
        test_dates = set(test_sub["date"].unique())
        train_dates = set(train_sub["date"].unique())
        assert len(test_dates.intersection(train_dates)) == 0
        
        temporal_summary.append({
            "season": s_name,
            "start_date": start_d,
            "end_date": end_d,
            "calendar_days": (pd.to_datetime(end_d) - pd.to_datetime(start_d)).days + 1,
            "test_samples": len(test_sub),
            "train_samples": len(train_sub),
            "test_stations": test_sub["station_id"].nunique(),
            "class_distribution": test_sub["target_aqi_overpass_category"].value_counts().to_dict()
        })
        logger.info("  Season %s (%s to %s): %d test samples, %d train samples",
                    s_name, start_d, end_d, len(test_sub), len(train_sub))
        
    out_path = EVAL_DIR / "temporal_holdout_splits.parquet"
    st_eval_temp.to_parquet(out_path, index=False)
    logger.info("Saved temporal holdout splits to %s", out_path)
    
    return st_eval_temp, temporal_summary


def execute_split_generation():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    
    # 1. Evaluation Population
    delhi_meta, st_eval = generate_evaluation_population()
    
    # 2. Station-Grouped 5-Fold
    st_splits, fold_summary = generate_station_grouped_splits(delhi_meta, st_eval)
    
    # 3. Spatial Block Evaluation
    block_splits, block_summary = generate_spatial_block_splits(delhi_meta, st_eval)
    
    # 4. Buffered Spatial Holdout (5 km and 10 km)
    buf_splits, buffer_summary = generate_buffered_holdout_splits(delhi_meta, st_eval, block_splits)
    
    # 5. Temporal Seasonal Holdout
    temp_splits, temporal_summary = generate_temporal_seasonal_splits(st_eval)
    
    # 6. Build Master Evaluation Protocol Manifest JSON
    protocol_manifest = {
        "milestone": "Checkpoint 3-F (CP3-F: Spatial Evaluation Protocols)",
        "created_at": datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "evaluation_population": {
            "eligible_delhi_stations": len(delhi_meta),
            "excluded_stations": 1,
            "excluded_station_name": "Aya Nagar Delhi IMD (CPCB_DEL_004, Haryana)",
            "monitored_cells_occupied": int(delhi_meta["associated_cell_id"].nunique()),
            "total_valid_station_days": len(st_eval),
            "metric_projected_crs": "MODIS Sinusoidal Tile h24v06 (Meters)"
        },
        "protocols": {
            "protocol_a_station_grouped_5fold": fold_summary,
            "protocol_b_geographic_spatial_blocks": block_summary,
            "protocol_c_buffered_spatial_holdout": buffer_summary,
            "protocol_d_temporal_seasonal_holdout": temporal_summary
        }
    }
    
    manifest_json_path = EVAL_DIR / "evaluation_protocol_manifest.json"
    with open(manifest_json_path, "w") as fp:
        json.dump(protocol_manifest, fp, indent=2)
    logger.info("Saved evaluation protocol manifest to %s", manifest_json_path)
    
    logger.info("=== Split Generation Completed Successfully in %.2f seconds! ===", time.time() - t0)
    return True


if __name__ == "__main__":
    execute_split_generation()
