"""
Phase 0 Input and Baseline Audit for Checkpoint 3-F.
Inspects Master Panel, Ground Station Targets, Grid Targets, Metadata, and CRS.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PANEL_PATH = PROCESSED_DIR / "master_panel" / "master_analytical_panel_2023.parquet"
STATION_TARGETS_PATH = PROCESSED_DIR / "ground_targets" / "ground_station_targets_daily.parquet"
GRID_TARGETS_PATH = PROCESSED_DIR / "ground_targets" / "ground_grid_targets_daily.parquet"
META_PATH = PROCESSED_DIR / "ground_targets" / "ground_stations_metadata.parquet"
IDW_LOSO_PATH = PROCESSED_DIR / "ground_targets" / "idw_loso_validation_predictions.parquet"

def audit_inputs():
    print("=== PHASE 0 INPUT & BASELINE AUDIT ===")
    
    # 1. Master Panel
    panel = pd.read_parquet(PANEL_PATH)
    print(f"Master Analytical Panel: {panel.shape[0]:,} rows x {panel.shape[1]} columns")
    print(f"Unique dates: {panel['date'].nunique()}, Unique cells: {panel['cell_id'].nunique()}")
    
    # 2. Ground Station Targets (Station-day level)
    st_df = pd.read_parquet(STATION_TARGETS_PATH)
    print(f"\nGround Station Targets (station-day): {st_df.shape[0]:,} rows x {st_df.shape[1]} columns")
    print(f"Unique stations: {st_df['station_id'].nunique()}, Unique dates: {st_df['date'].nunique()}")
    print("Columns:", st_df.columns.tolist())
    
    # 3. Ground Grid Targets (Grid-day level)
    grid_df = pd.read_parquet(GRID_TARGETS_PATH)
    print(f"\nGround Grid Targets (grid-day): {grid_df.shape[0]:,} rows x {grid_df.shape[1]} columns")
    print(f"Unique cells: {grid_df['cell_id'].nunique()}, Unique dates: {grid_df['date'].nunique()}")
    print("Columns:", grid_df.columns.tolist())
    
    # 4. Stations Metadata
    meta = pd.read_parquet(META_PATH)
    print(f"\nStations Metadata: {meta.shape[0]} stations")
    print("Columns:", meta.columns.tolist())
    print("Delhi Eligible vs Excluded:")
    print(meta["is_eligible_delhi_evaluation"].value_counts().to_dict())
    
    # Check Collocated stations
    dup_cells = meta[meta["associated_cell_id"].duplicated(keep=False)]
    print("\nCollocated Station Pairs mapping to same cell:")
    for cid, group in dup_cells.groupby("associated_cell_id"):
        st_list = group["station_name"].tolist()
        st_ids = group["station_id"].tolist()
        print(f"  Cell {cid}: {st_ids} -> {st_list}")
        
    # 5. Check NAQI Class distribution at Station Level and Grid Level
    delhi_stations = st_df[st_df["is_eligible_delhi_evaluation"]]
    valid_overpass_st = delhi_stations[delhi_stations["target_aqi_overpass"].notna()]
    print(f"\nValid Overpass Observations (Station-level, Delhi eligible): {len(valid_overpass_st):,}")
    print("Class distribution (Station level):")
    print(valid_overpass_st["target_aqi_overpass_category"].value_counts().to_dict())
    
    delhi_grid = grid_df[grid_df["is_eligible_delhi_evaluation"]]
    valid_overpass_grid = delhi_grid[delhi_grid["grid_ground_aqi_overpass"].notna()]
    print(f"\nValid Overpass Observations (Grid level, Delhi eligible): {len(valid_overpass_grid):,}")
    print("Class distribution (Grid level):")
    print(valid_overpass_grid["grid_ground_aqi_overpass_category"].value_counts().to_dict())
    
    # 6. Check Sinusoidal Projected Coordinates in metadata
    print("\nStation Coordinates CRS check:")
    print("sin_x range:", meta["sin_x"].min(), "to", meta["sin_x"].max())
    print("sin_y range:", meta["sin_y"].min(), "to", meta["sin_y"].max())
    
    print("\nPhase 0 Audit Complete.")

if __name__ == "__main__":
    audit_inputs()
