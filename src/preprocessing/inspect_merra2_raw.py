"""
Inspect and validate all 365 authentic NASA MERRA-2 daily NetCDF files.
Path: data/raw/merra2/authentic/
"""

import json
import time
from pathlib import Path
from datetime import datetime, timedelta
import netCDF4
import numpy as np

def inspect_all_merra2():
    start_time = time.time()
    merra_dir = Path("data/raw/merra2/authentic")
    files = sorted(merra_dir.glob("MERRA2_delhi_authentic_*.nc"))
    print(f"Total files found: {len(files)}")
    assert len(files) == 365, f"Expected 365 files, found {len(files)}"

    expected_dates = [datetime(2023, 1, 1) + timedelta(days=i) for i in range(365)]
    expected_date_strs = [d.strftime("%Y%m%d") for d in expected_dates]
    
    actual_dates = []
    total_time_steps = 0
    var_names = ["PBLH", "T2M", "U10M", "V10M", "QV2M", "PS", "RH"]
    var_stats = {v: {"nan_count": 0, "min": float("inf"), "max": float("-inf"), "sum": 0.0, "count": 0} for v in var_names}
    var_units = {}
    
    first_file = files[0]
    with netCDF4.Dataset(first_file, "r") as nc:
        for v in var_names:
            var_units[v] = nc.variables[v].units if hasattr(nc.variables[v], "units") else "N/A"
        lats = nc.variables["lat"][:].tolist()
        lons = nc.variables["lon"][:].tolist()

    for idx, f in enumerate(files):
        date_str = f.stem.split("_")[-1]
        actual_dates.append(date_str)
        
        with netCDF4.Dataset(f, "r") as nc:
            n_t = nc.variables["time"].shape[0]
            total_time_steps += n_t
            assert n_t == 24, f"File {f.name} has {n_t} hours, expected 24"
            
            for v in var_names:
                arr = nc.variables[v][:]
                # Check masked array
                if np.ma.is_masked(arr):
                    nan_c = int(np.ma.count_masked(arr))
                    unmasked = arr.compressed()
                else:
                    nan_c = int(np.isnan(arr).sum())
                    unmasked = arr[~np.isnan(arr)]
                
                var_stats[v]["nan_count"] += nan_c
                if len(unmasked) > 0:
                    var_stats[v]["min"] = min(var_stats[v]["min"], float(np.min(unmasked)))
                    var_stats[v]["max"] = max(var_stats[v]["max"], float(np.max(unmasked)))
                    var_stats[v]["sum"] += float(np.sum(unmasked))
                    var_stats[v]["count"] += len(unmasked)

    # Compute means
    for v in var_names:
        c = var_stats[v]["count"]
        var_stats[v]["mean"] = var_stats[v]["sum"] / c if c > 0 else 0.0
        del var_stats[v]["sum"]
        var_stats[v]["units"] = var_units[v]

    summary = {
        "total_files": len(files),
        "expected_date_count": len(expected_date_strs),
        "actual_date_count": len(actual_dates),
        "dates_match_calendar_2023": actual_dates == expected_date_strs,
        "total_hourly_timestamps": total_time_steps,
        "expected_hourly_timestamps": 365 * 24,
        "timestamps_match": total_time_steps == 8760,
        "lats": lats,
        "lons": lons,
        "spatial_resolution": "0.5 deg lat x 0.625 deg lon",
        "variable_statistics": var_stats,
        "elapsed_seconds": round(time.time() - start_time, 2)
    }

    print(json.dumps(summary, indent=2))
    
    # Save raw inspection manifest
    out_path = Path("data/raw/merra2/authentic/merra2_raw_inspection_summary.json")
    with open(out_path, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"Saved raw inspection summary to {out_path}")

if __name__ == "__main__":
    inspect_all_merra2()
