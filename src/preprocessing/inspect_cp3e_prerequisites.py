"""
Prerequisite inspection script for Checkpoint 3-E Master Analytical Panel.
Inspects schemas, row counts, unique keys, date formats, and column names.
"""

import json
from pathlib import Path
import pandas as pd

sources = {
    "grid": "data/processed/master_grid_geometry.parquet",
    "modis": "data/processed/satellite_attribution/modis_aod_grid_daily.parquet",
    "s5p": "data/processed/satellite_attribution/sentinel5p_footprints/sentinel5p_grid_daily.parquet",
    "merra2_overpass": "data/processed/meteorology/merra2_grid_overpass.parquet",
    "merra2_daily": "data/processed/meteorology/merra2_grid_daily.parquet",
    "ground_grid": "data/processed/ground_targets/ground_grid_targets_daily.parquet"
}

summary = {}

for name, rel_path in sources.items():
    p = Path(rel_path)
    if not p.exists():
        print(f"ERROR: {rel_path} does not exist!")
        continue
    
    df = pd.read_parquet(p)
    info = {
        "path": rel_path,
        "exists": True,
        "size_mb": round(p.stat().st_size / (1024**2), 2),
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "dtypes": {c: str(df[c].dtype) for c in df.columns}
    }
    
    if "cell_id" in df.columns:
        info["unique_cell_ids"] = int(df["cell_id"].nunique())
        info["sample_cell_ids"] = df["cell_id"].head(3).tolist()
    elif "grid_id" in df.columns:
        info["unique_grid_ids"] = int(df["grid_id"].nunique())
        info["sample_grid_ids"] = df["grid_id"].head(3).tolist()

    if "date" in df.columns:
        info["unique_dates"] = int(df["date"].nunique())
        info["min_date"] = str(df["date"].min())
        info["max_date"] = str(df["date"].max())
        info["sample_date"] = str(df["date"].iloc[0])
        info["date_dtype"] = str(df["date"].dtype)

    summary[name] = info
    print(f"=== {name.upper()} ===")
    print(f"Path: {rel_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    if "cell_id" in df.columns:
        print(f"Unique cell_ids: {info.get('unique_cell_ids')}")
    if "date" in df.columns:
        print(f"Unique dates: {info.get('unique_dates')}, Range: {info.get('min_date')} to {info.get('max_date')}")
    print("------------------------------------------")

out_json = Path("data/processed/master_panel/prerequisite_inspection_summary.json")
out_json.parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w") as fp:
    json.dump(summary, fp, indent=2)

print(f"Saved summary to {out_json}")
