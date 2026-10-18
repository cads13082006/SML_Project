import os
import glob
import hashlib
import pandas as pd
import numpy as np

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def audit():
    print("=" * 80)
    print("STAGE 1 BATCH AUDIT: 2023-01-01 to 2023-01-14")
    print("=" * 80)

    # 1. Sentinel-5P
    s5p_files = sorted(glob.glob("data/raw/sentinel5p/batch1_cropped/*.parquet"))
    print(f"\n1. SENTINEL-5P CROPPED PARQUET FILES ({len(s5p_files)} files):")
    total_s5p_rows = 0
    total_s5p_qa50 = 0
    total_s5p_bytes = 0
    s5p_records = []

    for f in s5p_files:
        sz = os.path.getsize(f)
        h = sha256(f)
        total_s5p_bytes += sz
        df = pd.read_parquet(f)
        n = len(df)
        total_s5p_rows += n
        qa50 = (df['qa_value'] > 0.50).sum() if n > 0 else 0
        total_s5p_qa50 += qa50
        no2_valid = df.loc[df['qa_value'] > 0.50, 'tropospheric_no2_mol_m2'] if n > 0 else pd.Series(dtype=float)
        mean_no2 = no2_valid.mean() if len(no2_valid) > 0 else np.nan
        min_no2 = no2_valid.min() if len(no2_valid) > 0 else np.nan
        max_no2 = no2_valid.max() if len(no2_valid) > 0 else np.nan
        date_str = df['date'].iloc[0] if n > 0 else "2023-01-09"
        orbit = df['orbit_number'].iloc[0] if n > 0 else 27153
        
        s5p_records.append({
            'filename': os.path.basename(f),
            'date': date_str,
            'orbit': orbit,
            'size_bytes': sz,
            'rows': n,
            'qa_gt_50': qa50,
            'mean_no2': mean_no2,
            'min_no2': min_no2,
            'max_no2': max_no2,
            'sha256': h
        })
        print(f"  {os.path.basename(f)}: sz={sz/1024:.2f}KB, rows={n}, qa>0.5={qa50}, mean_NO2={mean_no2:.6e}, sha256={h[:12]}...")

    print(f"\n  Sentinel-5P Summary:")
    print(f"    Total files: {len(s5p_files)}")
    print(f"    Total rows (Delhi pixel passes): {total_s5p_rows}")
    print(f"    Total QA>0.50: {total_s5p_qa50} ({total_s5p_qa50/max(1, total_s5p_rows)*100:.2f}%)")
    print(f"    Total Cropped Size: {total_s5p_bytes/1024:.2f} KB ({total_s5p_bytes} bytes)")

    # 2. MODIS MAIAC
    modis_files = sorted(glob.glob("data/raw/modis_aod/batch1_cropped/*.parquet"))
    print(f"\n2. MODIS MAIAC AOD CROPPED PARQUET FILES ({len(modis_files)} files):")
    total_modis_rows = 0
    total_modis_valid = 0
    total_modis_cloud = 0
    total_modis_fill = 0
    total_modis_bytes = 0
    modis_records = []

    for f in modis_files:
        sz = os.path.getsize(f)
        h = sha256(f)
        total_modis_bytes += sz
        df = pd.read_parquet(f)
        n = len(df)
        total_modis_rows += n
        val = df['is_valid_aod'].sum()
        total_modis_valid += val
        cld = (df['cloud_mask'] == 'Cloud').sum()
        total_modis_cloud += cld
        fil = df['is_fill'].sum()
        total_modis_fill += fil
        valid_series = df.loc[df['is_valid_aod'], 'aod_055']
        mean_aod = valid_series.mean() if val > 0 else np.nan
        min_aod = valid_series.min() if val > 0 else np.nan
        max_aod = valid_series.max() if val > 0 else np.nan
        doy = df['day_of_year'].iloc[0]
        dt = df['date'].iloc[0]
        
        modis_records.append({
            'filename': os.path.basename(f),
            'date': dt,
            'doy': doy,
            'size_bytes': sz,
            'rows': n,
            'valid_aod': val,
            'cloud': cld,
            'fill': fil,
            'mean_aod': mean_aod,
            'min_aod': min_aod,
            'max_aod': max_aod,
            'sha256': h
        })
        print(f"  {os.path.basename(f)}: sz={sz/1024:.2f}KB, rows={n}, valid={val}, cloud={cld}, fill={fil}, mean_AOD={mean_aod:.3f}, sha256={h[:12]}...")

    print(f"\n  MODIS MAIAC Summary:")
    print(f"    Total files: {len(modis_files)}")
    print(f"    Total rows (Delhi pixel passes): {total_modis_rows}")
    print(f"    Total Clear-sky Valid AOD: {total_modis_valid} ({total_modis_valid/max(1, total_modis_rows)*100:.2f}%)")
    print(f"    Total Cloud Pixels: {total_modis_cloud}")
    print(f"    Total Fill Pixels: {total_modis_fill}")
    print(f"    Total Cropped Size: {total_modis_bytes/1024:.2f} KB ({total_modis_bytes} bytes)")

    # 3. MERRA-2
    print(f"\n3. MERRA-2 METEOROLOGICAL DATA (Jan 1 to Jan 14):")
    merra2_dates = pd.date_range("2023-01-01", "2023-01-14", freq="D").strftime("%Y-%m-%d").tolist()
    merra2_files = []
    merra2_bytes = 0
    for d in merra2_dates:
        p = f"data/raw/merra2/authentic/MERRA2_delhi_authentic_{d.replace('-', '')}.nc"
        if os.path.exists(p):
            merra2_files.append(p)
            merra2_bytes += os.path.getsize(p)
            h = sha256(p)
            print(f"  {os.path.basename(p)}: sz={os.path.getsize(p)/1024:.2f}KB, sha256={h[:12]}...")
    print(f"    Found daily files: {len(merra2_files)} / 14")
    print(f"    Total raw netCDF size: {merra2_bytes / 1024:.2f} KB ({merra2_bytes / (1024*1024):.2f} MB)")
    
    # 4. CPCB Ground Reference
    print(f"\n4. CPCB GROUND REFERENCE (Jan 1 to Jan 14):")
    cpcb_raw_df = pd.read_csv("data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv")
    cpcb_raw_df['Date'] = pd.to_datetime(cpcb_raw_df['Date']).dt.strftime('%Y-%m-%d')
    cpcb_raw_b1 = cpcb_raw_df[cpcb_raw_df['Date'].isin(merra2_dates)]
    print(f"    Raw station-days in Jan 1-14: {len(cpcb_raw_b1)}")
    print(f"    Raw distinct stations (Station Name): {cpcb_raw_b1['Station Name'].nunique()}")
    print(f"    Raw duplicates (Date + Station Name): {cpcb_raw_b1.duplicated(subset=['Date', 'Station Name']).sum()}")
    
    cpcb_pilot_df = pd.read_csv("data/processed/cp2_pilot/cpcb_ground_cleaned_pilot.csv")
    cpcb_pilot_df['Date'] = pd.to_datetime(cpcb_pilot_df['Date']).dt.strftime('%Y-%m-%d')
    cpcb_pilot_b1 = cpcb_pilot_df[cpcb_pilot_df['Date'].isin(merra2_dates)]
    print(f"    Cleaned station-days in Jan 1-14: {len(cpcb_pilot_b1)}")
    print(f"    Cleaned distinct stations (Station Name): {cpcb_pilot_b1['Station Name'].nunique()}")
    print(f"    Cleaned duplicates (Date + Station Name): {cpcb_pilot_b1.duplicated(subset=['Date', 'Station Name']).sum()}")
    print(f"    Daily Mean AQI: {cpcb_pilot_b1['aqi_daily_mean'].mean():.2f}")
    print(f"    Overpass Mean AQI (10:00-14:00): {cpcb_pilot_b1['aqi_overpass_mean'].mean():.2f}")
    print(f"    NAQI Categories: {cpcb_pilot_b1['verified_naqi_category'].value_counts().to_dict()}")

    # 5. Scratch & Temp Cleanup Audit
    temp_dir = "data/raw/batch1_temp"
    print(f"\n5. DISK SPACE & TEMPORARY BUFFER AUDIT:")
    print(f"    Temp directory 'data/raw/batch1_temp' exists: {os.path.exists(temp_dir)}")
    if os.path.exists(temp_dir):
        files_left = os.listdir(temp_dir)
        print(f"    Files remaining in temp: {files_left}")
    else:
        print("    Temp directory clean: 0 bytes retained.")
    
    total_batch_storage = total_s5p_bytes + total_modis_bytes
    ten_gb_bytes = 10 * 1024 * 1024 * 1024
    print(f"    Total Permanent Batch 1 Storage Added: {total_batch_storage / 1024:.2f} KB ({total_batch_storage / (1024*1024):.4f} MB)")
    print(f"    Storage limit: 10.00 GB ({ten_gb_bytes} bytes)")
    print(f"    Buffer utilization: {total_batch_storage / ten_gb_bytes * 100:.6f}% of 10 GB limit")

if __name__ == "__main__":
    audit()
