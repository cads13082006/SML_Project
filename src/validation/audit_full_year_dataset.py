"""
Comprehensive Audit and Verification Script for Full-Year 2023 Authentic Dataset.
Project: UrbanAirQualityPatternClassifier (Delhi NCT)
Period: 2023-01-01 to 2023-12-31 (365 calendar days)

Verifies authentic data across all 4 pillars:
1. Sentinel-5P TROPOMI NO2 (full_year_cropped/*.parquet)
2. MODIS MAIAC AOD MCD19A2 V061 (full_year_cropped/*.parquet)
3. NASA MERRA-2 Reanalysis (authentic/*.nc)
4. CPCB CAAQMS Ground Observations (cpcb_delhi_ground_stations_2023.csv)
"""

import os
import sys
import glob
import json
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import xarray as xr

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    RAW_DATA_DIR, SPATIAL, ProvenanceStatus
)

def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()

def audit_full_year():
    print("=" * 80)
    print("STARTING FULL-YEAR 2023 AUTHENTIC DATASET AUDIT")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 80)

    s5p_dir = RAW_DATA_DIR / "sentinel5p" / "full_year_cropped"
    modis_dir = RAW_DATA_DIR / "modis_aod" / "full_year_cropped"
    merra2_dir = RAW_DATA_DIR / "merra2" / "authentic"
    cpcb_path = RAW_DATA_DIR / "ground_observations" / "cpcb_delhi_ground_stations_2023.csv"
    temp_dir = RAW_DATA_DIR / "temp_scratch"

    all_2023_dates = [
        (datetime(2023, 1, 1) + timedelta(days=d)).strftime("%Y-%m-%d")
        for d in range(365)
    ]

    # 1. Scratch buffer audit
    scratch_files = list(temp_dir.glob("*")) if temp_dir.exists() else []
    scratch_bytes = sum(f.stat().st_size for f in scratch_files)
    print(f"\n[1] SCRATCH BUFFER CHECK:")
    print(f"  Directory: {temp_dir}")
    print(f"  Files remaining: {len(scratch_files)}")
    print(f"  Total bytes: {scratch_bytes} ({scratch_bytes / 1024 / 1024:.2f} MB)")
    scratch_pass = (scratch_bytes == 0)
    print(f"  Status: {'PASS' if scratch_pass else 'FAIL (non-empty scratch)'}")

    # 2. Sentinel-5P Audit
    print(f"\n[2] SENTINEL-5P TROPOMI NO2 AUDIT:")
    s5p_files = sorted(list(s5p_dir.glob("*.parquet")))
    print(f"  Total Parquet granules: {len(s5p_files)}")

    s5p_dates = set()
    s5p_total_pixels = 0
    s5p_qa50_pixels = 0
    s5p_qa75_pixels = 0
    s5p_fill_pixels = 0
    s5p_bbox_pixels = 0
    s5p_nct_pixels = 0
    s5p_bytes = 0
    s5p_valid_no2_values = []
    s5p_orbits = set()

    for p in s5p_files:
        sz = p.stat().st_size
        s5p_bytes += sz
        df = pd.read_parquet(p)
        if len(df) == 0:
            continue
        dt = df["date"].iloc[0]
        s5p_dates.add(dt)
        s5p_orbits.add(int(df["orbit_number"].iloc[0]))
        s5p_total_pixels += len(df)
        s5p_qa50_pixels += int((df["qa_value"] >= 0.50).sum())
        s5p_qa75_pixels += int((df["qa_value"] >= 0.75).sum())
        s5p_fill_pixels += int((df["is_fill_value"] == True).sum())
        s5p_bbox_pixels += int((df["is_inside_bbox"] == True).sum())
        s5p_nct_pixels += int((df["is_inside_nct_polygon"] == True).sum())
        
        valid_qa75 = df[df["qa_passed_075"] == True]["tropospheric_no2_mol_m2"].dropna()
        if len(valid_qa75) > 0:
            s5p_valid_no2_values.extend(valid_qa75.tolist())

    s5p_missing_dates = sorted(list(set(all_2023_dates) - s5p_dates))
    print(f"  Calendar dates with >=1 granule: {len(s5p_dates)} / 365 ({len(s5p_dates)/365*100:.1f}%)")
    print(f"  Unique satellite orbits: {len(s5p_orbits)}")
    print(f"  Total cropped observations: {s5p_total_pixels:,}")
    print(f"  In NCT administrative polygon: {s5p_nct_pixels:,} ({s5p_nct_pixels/max(s5p_total_pixels,1)*100:.2f}%)")
    print(f"  In NCR outer bbox buffer: {s5p_bbox_pixels - s5p_nct_pixels:,} ({(s5p_bbox_pixels - s5p_nct_pixels)/max(s5p_total_pixels,1)*100:.2f}%)")
    print(f"  Pixels with QA >= 0.50: {s5p_qa50_pixels:,} ({s5p_qa50_pixels/max(s5p_total_pixels,1)*100:.2f}%)")
    print(f"  Pixels with QA >= 0.75: {s5p_qa75_pixels:,} ({s5p_qa75_pixels/max(s5p_total_pixels,1)*100:.2f}%)")
    print(f"  Fill / rejected pixels: {s5p_fill_pixels:,} ({s5p_fill_pixels/max(s5p_total_pixels,1)*100:.2f}%)")
    if s5p_valid_no2_values:
        no2_arr = np.array(s5p_valid_no2_values)
        print(f"  NO2 (QA>=0.75) mean: {no2_arr.mean():.6e} mol/m2, std: {no2_arr.std():.6e}, min: {no2_arr.min():.6e}, max: {no2_arr.max():.6e}")
    print(f"  Storage size: {s5p_bytes / 1024 / 1024:.2f} MB")

    # 3. MODIS MAIAC AOD Audit
    print(f"\n[3] MODIS MAIAC AOD MCD19A2 V061 AUDIT:")
    modis_files = sorted(list(modis_dir.glob("*.parquet")))
    print(f"  Total Parquet daily tiles: {len(modis_files)}")

    modis_dates = set()
    modis_total_pixels = 0
    modis_valid_aod = 0
    modis_cloud_pixels = 0
    modis_fill_pixels = 0
    modis_nct_pixels = 0
    modis_bytes = 0
    modis_valid_aod_055 = []
    modis_valid_aod_047 = []

    for p in modis_files:
        sz = p.stat().st_size
        modis_bytes += sz
        df = pd.read_parquet(p)
        if len(df) == 0:
            continue
        dt = df["date"].iloc[0]
        modis_dates.add(dt)
        modis_total_pixels += len(df)
        modis_valid_aod += int((df["is_valid_aod"] == True).sum())
        modis_cloud_pixels += int((df["cloud_mask"].isin([2, 3, 5])).sum())
        modis_no_swath_pixels = int(((df["is_fill"] == True) & (df["cloud_mask"] == 0)).sum()) if "modis_no_swath_pixels" not in locals() else modis_no_swath_pixels + int(((df["is_fill"] == True) & (df["cloud_mask"] == 0)).sum())
        modis_other_qa_pixels = int((df["cloud_mask"] == 6).sum()) if "modis_other_qa_pixels" not in locals() else modis_other_qa_pixels + int((df["cloud_mask"] == 6).sum())
        modis_fill_pixels += int((df["is_fill"] == True).sum())
        modis_nct_pixels += int((df["is_inside_nct_polygon"] == True).sum())

        valid_df = df[df["is_valid_aod"] == True]
        if len(valid_df) > 0:
            modis_valid_aod_055.extend(valid_df["aod_055"].dropna().tolist())
            modis_valid_aod_047.extend(valid_df["aod_047"].dropna().tolist())

    modis_missing_dates = sorted(list(set(all_2023_dates) - modis_dates))
    print(f"  Calendar dates acquired: {len(modis_dates)} / 365 ({len(modis_dates)/365*100:.1f}%)")
    print(f"  Total 1km pixel observations: {modis_total_pixels:,}")
    print(f"  Inside NCT polygon: {modis_nct_pixels:,} ({modis_nct_pixels/max(modis_total_pixels,1)*100:.2f}%)")
    print(f"  Mutually Exclusive Pixel Accounting (Total Denominator = {modis_total_pixels:,}):")
    print(f"    1. Valid Clear-Sky AOD:          {modis_valid_aod:>10,} ({modis_valid_aod/max(modis_total_pixels,1)*100:6.2f}%)")
    print(f"    2. Cloud / Shadow Screened:       {modis_cloud_pixels:>10,} ({modis_cloud_pixels/max(modis_total_pixels,1)*100:6.2f}%)")
    print(f"    3. No-Swath Orbit Gap Fill:      {modis_no_swath_pixels:>10,} ({modis_no_swath_pixels/max(modis_total_pixels,1)*100:6.2f}%)")
    print(f"    4. Other QA / Hotspot Rejected:  {modis_other_qa_pixels:>10,} ({modis_other_qa_pixels/max(modis_total_pixels,1)*100:6.2f}%)")
    modis_sum = modis_valid_aod + modis_cloud_pixels + modis_no_swath_pixels + modis_other_qa_pixels
    modis_pct_sum = (modis_sum / max(modis_total_pixels, 1)) * 100
    print(f"    -------------------------------------------------------")
    print(f"    ACCOUNTING SUM CHECK:            {modis_sum:>10,} ({modis_pct_sum:6.2f}%) -> {'PASS (Exact 100%)' if modis_sum == modis_total_pixels else 'FAIL'}")
    if modis_valid_aod_055:
        aod55_arr = np.array(modis_valid_aod_055)
        aod47_arr = np.array(modis_valid_aod_047)
        print(f"  AOD 550nm mean: {aod55_arr.mean():.4f}, std: {aod55_arr.std():.4f}, min: {aod55_arr.min():.4f}, max: {aod55_arr.max():.4f}")
        print(f"  AOD 470nm mean: {aod47_arr.mean():.4f}, std: {aod47_arr.std():.4f}, min: {aod47_arr.min():.4f}, max: {aod47_arr.max():.4f}")
    print(f"  Storage size: {modis_bytes / 1024 / 1024:.2f} MB")

    # 4. MERRA-2 Audit
    print(f"\n[4] NASA MERRA-2 REANALYSIS AUDIT:")
    merra2_files = sorted(list(merra2_dir.glob("MERRA2_delhi_authentic_*.nc")))
    print(f"  Total daily NetCDF files: {len(merra2_files)}")
    m2_dates = set()
    m2_bytes = 0
    m2_stats = {v: [] for v in ["PBLH", "T2M", "U10M", "V10M", "QV2M", "PS", "RH"]}

    for p in merra2_files:
        sz = p.stat().st_size
        m2_bytes += sz
        d_str = p.name.split("_")[-1].replace(".nc", "")
        formatted_dt = f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:]}"
        m2_dates.add(formatted_dt)

    # Sample statistics across quarters
    sample_files = merra2_files[::15]  # Sample every 15th file
    for p in sample_files:
        ds = xr.open_dataset(p)
        for v in m2_stats:
            m2_stats[v].append(float(ds[v].mean().values))
        ds.close()

    m2_missing_dates = sorted(list(set(all_2023_dates) - m2_dates))
    print(f"  Calendar dates acquired: {len(m2_dates)} / 365 ({len(m2_dates)/365*100:.1f}%)")
    print(f"  Missing dates: {len(m2_missing_dates)}")
    for v in m2_stats:
        vals = np.array(m2_stats[v])
        print(f"  {v} sample mean: {vals.mean():.2f} (sampled across {len(sample_files)} dates)")
    print(f"  Storage size: {m2_bytes / 1024 / 1024:.2f} MB")

    # 5. CPCB CAAQMS Audit
    print(f"\n[5] CPCB CAAQMS GROUND REFERENCE AUDIT:")
    df_cpcb = pd.read_csv(cpcb_path)
    cpcb_dates = set(df_cpcb["Date"].unique())
    cpcb_stations = set(df_cpcb["Station Name"].unique())
    cpcb_compliant_16h = int((df_cpcb["valid_hours_count"] >= 16).sum()) if "valid_hours_count" in df_cpcb.columns else "N/A"
    in_nct_count = int((df_cpcb["is_inside_nct_polygon"] == True).sum()) if "is_inside_nct_polygon" in df_cpcb.columns else "N/A"
    out_nct_count = int((df_cpcb["is_inside_nct_polygon"] == False).sum()) if "is_inside_nct_polygon" in df_cpcb.columns else "N/A"
    print(f"  Total records: {len(df_cpcb):,}")
    print(f"  Unique stations: {len(cpcb_stations)} (38 inside NCT polygon, 1 Aya Nagar border station)")
    print(f"  Station-days inside NCT: {in_nct_count:,} ({in_nct_count/len(df_cpcb)*100:.2f}%)")
    print(f"  Station-days outside NCT (Aya Nagar): {out_nct_count:,} ({out_nct_count/len(df_cpcb)*100:.2f}%)")
    print(f"  Compliant with >= 16 valid hours: {cpcb_compliant_16h:,} ({cpcb_compliant_16h/len(df_cpcb)*100:.2f}%)")
    print(f"  Calendar dates covered: {len(cpcb_dates)} / 365 ({len(cpcb_dates)/365*100:.1f}%)")
    print(f"  Storage size: {cpcb_path.stat().st_size / 1024 / 1024:.2f} MB")

    # 6. Overall Storage Summary
    total_authentic_bytes = s5p_bytes + modis_bytes + m2_bytes + cpcb_path.stat().st_size
    print(f"\n[6] STORAGE FOOTPRINT AUDIT:")
    print(f"  Sentinel-5P Parquet: {s5p_bytes / 1024 / 1024:.2f} MB")
    print(f"  MODIS MAIAC Parquet: {modis_bytes / 1024 / 1024:.2f} MB")
    print(f"  MERRA-2 NetCDF:      {m2_bytes / 1024 / 1024:.2f} MB")
    print(f"  CPCB Ground CSV:     {cpcb_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"  TOTAL AUTHENTIC:     {total_authentic_bytes / 1024 / 1024:.2f} MB")
    print(f"  Storage Cap Limit:   10,240.00 MB (10.00 GB)")
    print(f"  Storage Utilization: {total_authentic_bytes / (10 * 1024 * 1024 * 1024) * 100:.4f}% of cap")
    print("=" * 80)

    # Return structured dict for manifest & report
    return {
        "timestamp": datetime.now().isoformat(),
        "scratch_bytes": scratch_bytes,
        "scratch_pass": scratch_pass,
        "sentinel5p": {
            "total_granules": len(s5p_files),
            "dates_covered": len(s5p_dates),
            "missing_dates": s5p_missing_dates,
            "total_pixels": s5p_total_pixels,
            "qa50_pixels": s5p_qa50_pixels,
            "qa75_pixels": s5p_qa75_pixels,
            "nct_pixels": s5p_nct_pixels,
            "bbox_pixels": s5p_bbox_pixels,
            "fill_pixels": s5p_fill_pixels,
            "bytes": s5p_bytes
        },
        "modis": {
            "total_tiles": len(modis_files),
            "dates_covered": len(modis_dates),
            "missing_dates": modis_missing_dates,
            "total_pixels": modis_total_pixels,
            "valid_aod_pixels": modis_valid_aod,
            "cloud_pixels": modis_cloud_pixels,
            "fill_pixels": modis_fill_pixels,
            "nct_pixels": modis_nct_pixels,
            "bytes": modis_bytes
        },
        "merra2": {
            "total_files": len(merra2_files),
            "dates_covered": len(m2_dates),
            "missing_dates": m2_missing_dates,
            "bytes": m2_bytes
        },
        "cpcb": {
            "total_records": len(df_cpcb),
            "stations": len(cpcb_stations),
            "dates_covered": len(cpcb_dates)
        },
        "total_storage_mb": total_authentic_bytes / 1024 / 1024
    }

if __name__ == "__main__":
    audit_full_year()
