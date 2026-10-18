import glob
import os
import json
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point

def main():
    with open("data/raw/delhi_boundary/delhi_nct_boundary.geojson") as f:
        gj = json.load(f)
    nct_poly = shape(gj["features"][0]["geometry"])

    print("=" * 80)
    print("SENTINEL-5P DUAL-THRESHOLD & SPATIAL DOMAIN AUDIT")
    print("=" * 80)

    periods = [
        ("Winter (Jan 01-14)", "data/raw/sentinel5p/batch1_cropped/*.parquet", 14),
        ("Monsoon (Jul 01-07)", "data/raw/sentinel5p/seasonal_cropped/*202307*.parquet", 7),
        ("Post-Monsoon (Oct 01-07)", "data/raw/sentinel5p/seasonal_cropped/*202310*.parquet", 7)
    ]

    for label, pattern, n_days in periods:
        files = sorted(glob.glob(pattern))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        n_total = len(df)
        
        # Granule availability vs valid day availability
        granules_per_date = {}
        valid_days_qa50 = set()
        valid_days_qa75 = set()
        for f in files:
            d = pd.read_parquet(f)
            if len(d) > 0:
                dt_str = d["date"].iloc[0]
                granules_per_date[dt_str] = granules_per_date.get(dt_str, 0) + 1
                if (d["qa_value"] > 0.50).sum() > 0:
                    valid_days_qa50.add(dt_str)
                if (d["qa_value"] > 0.75).sum() > 0:
                    valid_days_qa75.add(dt_str)

        qa50_bbox = df[df["qa_value"] > 0.50]
        qa75_bbox = df[df["qa_value"] > 0.75]

        in_poly_mask = [nct_poly.contains(Point(lon, lat)) for lat, lon in zip(df["latitude"], df["longitude"])]
        df_poly = df[in_poly_mask]
        n_poly = len(df_poly)
        qa50_poly = df_poly[df_poly["qa_value"] > 0.50]
        qa75_poly = df_poly[df_poly["qa_value"] > 0.75]

        print(f"\n{label}:")
        print(f"  Total Granules: {len(files)} across {len(granules_per_date)} calendar dates (out of {n_days} target days)")
        print(f"  Granules per date: {granules_per_date}")
        print(f"  Calendar days with Granule Coverage: {len(granules_per_date)}/{n_days} ({len(granules_per_date)/n_days*100:.1f}%)")
        print(f"  Calendar days with Valid Pixels (QA>0.50): {len(valid_days_qa50)}/{n_days} ({len(valid_days_qa50)/n_days*100:.1f}%)")
        print(f"  Calendar days with Valid Pixels (QA>0.75): {len(valid_days_qa75)}/{n_days} ({len(valid_days_qa75)/n_days*100:.1f}%)")
        print(f"  -- Bounding Box Domain [28.40-28.88N, 76.84-77.35E] --")
        print(f"    Total Pixels: {n_total}")
        print(f"    QA > 0.50: {len(qa50_bbox)} ({len(qa50_bbox)/max(1, n_total)*100:.2f}%) | Mean NO2: {qa50_bbox['tropospheric_no2_mol_m2'].mean():.6e} +/- {qa50_bbox['tropospheric_no2_mol_m2'].std():.6e}")
        print(f"    QA > 0.75: {len(qa75_bbox)} ({len(qa75_bbox)/max(1, n_total)*100:.2f}%) | Mean NO2: {qa75_bbox['tropospheric_no2_mol_m2'].mean():.6e} +/- {qa75_bbox['tropospheric_no2_mol_m2'].std():.6e}")
        print(f"  -- Strict NCT Polygon Domain --")
        print(f"    Total Pixels: {n_poly} ({n_poly/max(1, n_total)*100:.2f}% of bbox)")
        print(f"    QA > 0.50: {len(qa50_poly)} ({len(qa50_poly)/max(1, n_poly)*100:.2f}%) | Mean NO2: {qa50_poly['tropospheric_no2_mol_m2'].mean():.6e} +/- {qa50_poly['tropospheric_no2_mol_m2'].std():.6e}")
        print(f"    QA > 0.75: {len(qa75_poly)} ({len(qa75_poly)/max(1, n_poly)*100:.2f}%) | Mean NO2: {qa75_poly['tropospheric_no2_mol_m2'].mean():.6e} +/- {qa75_poly['tropospheric_no2_mol_m2'].std():.6e}")

    print("\n" + "=" * 80)
    print("MODIS MAIAC AOD QA BITS & SPATIAL DOMAIN AUDIT")
    print("=" * 80)

    mod_periods = [
        ("Winter (Jan 01-14)", "data/raw/modis_aod/batch1_cropped/*.parquet", 14),
        ("Monsoon (Jul 01-07)", "data/raw/modis_aod/seasonal_cropped/*2023-07*.parquet", 7),
        ("Post-Monsoon (Oct 01-07)", "data/raw/modis_aod/seasonal_cropped/*2023-10*.parquet", 7)
    ]

    for label, pattern, n_days in mod_periods:
        files = sorted(glob.glob(pattern))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        n_total = len(df)

        in_poly_mask = [nct_poly.contains(Point(lon, lat)) for lat, lon in zip(df["latitude"], df["longitude"])]
        df_poly = df[in_poly_mask]
        n_poly = len(df_poly)

        # Days with clear pixels
        clear_days = df[df["is_valid_aod"]]["date"].nunique()

        raw_fill_bbox = df["is_fill"].sum()
        cloud_bbox = df["cloud_mask"].isin([2, 3, 5]).sum()
        no_obs_bbox = (df["cloud_mask"] == 0).sum()
        clear_valid_bbox = df["is_valid_aod"].sum()
        best_qa_bbox = (df["qa_aod"] == 0).sum()

        raw_fill_poly = df_poly["is_fill"].sum()
        cloud_poly = df_poly["cloud_mask"].isin([2, 3, 5]).sum()
        no_obs_poly = (df_poly["cloud_mask"] == 0).sum()
        clear_valid_poly = df_poly["is_valid_aod"].sum()

        print(f"\n{label} ({len(files)} daily tiles, {n_days} target days):")
        print(f"  Calendar days with valid clear-sky AOD: {clear_days}/{n_days} ({clear_days/n_days*100:.1f}%)")
        print(f"  -- Bounding Box Domain ({n_total:,} passes) --")
        print(f"    Raw Fill Value (-28672): {raw_fill_bbox:,} ({raw_fill_bbox/n_total*100:.2f}%)")
        print(f"    - Due to Cloud/Fog/Shadow (cloud_mask in [2,3,5]): {cloud_bbox:,} ({cloud_bbox/n_total*100:.2f}%)")
        print(f"    - Due to No Overpass Swath Coverage (cloud_mask == 0): {no_obs_bbox:,} ({no_obs_bbox/n_total*100:.2f}%)")
        print(f"    Clear-Sky Valid AOD (cloud_mask == 1): {clear_valid_bbox:,} ({clear_valid_bbox/n_total*100:.2f}%)")
        print(f"    Mean Clear AOD: {df.loc[df['is_valid_aod'], 'aod_055'].mean():.3f} +/- {df.loc[df['is_valid_aod'], 'aod_055'].std():.3f}")
        print(f"  -- Strict NCT Polygon Domain ({n_poly:,} passes, {n_poly/n_total*100:.2f}% of bbox) --")
        print(f"    Raw Fill Value (-28672): {raw_fill_poly:,} ({raw_fill_poly/n_poly*100:.2f}%)")
        print(f"    - Due to Cloud/Fog/Shadow: {cloud_poly:,} ({cloud_poly/n_poly*100:.2f}%)")
        print(f"    - Due to No Overpass Swath Coverage: {no_obs_poly:,} ({no_obs_poly/n_poly*100:.2f}%)")
        print(f"    Clear-Sky Valid AOD: {clear_valid_poly:,} ({clear_valid_poly/n_poly*100:.2f}%)")
        print(f"    Mean Clear AOD: {df_poly.loc[df_poly['is_valid_aod'], 'aod_055'].mean():.3f} +/- {df_poly.loc[df_poly['is_valid_aod'], 'aod_055'].std():.3f}")

if __name__ == "__main__":
    main()
