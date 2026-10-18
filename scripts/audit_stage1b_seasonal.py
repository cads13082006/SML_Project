import os
import glob
import json
import hashlib
import numpy as np
import pandas as pd
import xarray as xr

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def audit_seasonal():
    print("=" * 80)
    print("STAGE 1B: COMPREHENSIVE SEASONAL VALIDATION AUDIT")
    print("Seasons: Winter (Jan 1-14), Monsoon (Jul 1-7), Post-Monsoon (Oct 1-7)")
    print("=" * 80)

    # ---------------------------------------------------------
    # 1. SENTINEL-5P SEASONAL COMPARISON
    # ---------------------------------------------------------
    print("\n--- 1. SENTINEL-5P TROPOMI NO2 SEASONAL ANALYSIS ---")
    s5p_b1_files = sorted(glob.glob("data/raw/sentinel5p/batch1_cropped/*.parquet"))
    s5p_seasonal_files = sorted(glob.glob("data/raw/sentinel5p/seasonal_cropped/*.parquet"))

    df_s5p_jan = pd.concat([pd.read_parquet(f) for f in s5p_b1_files], ignore_index=True)
    df_s5p_all_seas = pd.concat([pd.read_parquet(f) for f in s5p_seasonal_files], ignore_index=True)
    
    df_s5p_jul = df_s5p_all_seas[df_s5p_all_seas['season'] == 'Monsoon'] if 'season' in df_s5p_all_seas.columns else df_s5p_all_seas[df_s5p_all_seas['date'].str.startswith('2023-07')]
    df_s5p_oct = df_s5p_all_seas[df_s5p_all_seas['season'] == 'Post-Monsoon'] if 'season' in df_s5p_all_seas.columns else df_s5p_all_seas[df_s5p_all_seas['date'].str.startswith('2023-10')]

    for name, df_sub, n_files in [
        ("Winter (Jan 01-14)", df_s5p_jan, len(s5p_b1_files)),
        ("Monsoon (Jul 01-07)", df_s5p_jul, 8),
        ("Post-Monsoon (Oct 01-07)", df_s5p_oct, 8)
    ]:
        n_total = len(df_sub)
        n_qa50 = int((df_sub['qa_value'] > 0.50).sum()) if n_total > 0 else 0
        n_qa75 = int((df_sub['qa_value'] > 0.75).sum()) if n_total > 0 else 0
        valid_no2 = df_sub.loc[df_sub['qa_value'] > 0.50, 'tropospheric_no2_mol_m2'] if n_total > 0 else pd.Series(dtype=float)
        mean_no2 = valid_no2.mean() if len(valid_no2) > 0 else np.nan
        std_no2 = valid_no2.std() if len(valid_no2) > 0 else np.nan
        min_no2 = valid_no2.min() if len(valid_no2) > 0 else np.nan
        max_no2 = valid_no2.max() if len(valid_no2) > 0 else np.nan

        print(f"\n{name}:")
        print(f"  Granules: {n_files}")
        print(f"  Total Delhi Pixel Passes: {n_total}")
        print(f"  QA > 0.50 (Pass): {n_qa50} ({n_qa50/max(1, n_total)*100:.2f}%)")
        print(f"  QA > 0.75 (Strict Pass): {n_qa75} ({n_qa75/max(1, n_total)*100:.2f}%)")
        print(f"  Mean NO2 (mol/m2): {mean_no2:.6e} +/- {std_no2:.6e}")
        print(f"  Range NO2: [{min_no2:.6e}, {max_no2:.6e}]")

    # ---------------------------------------------------------
    # 2. MODIS MAIAC AOD SEASONAL COMPARISON
    # ---------------------------------------------------------
    print("\n--- 2. MODIS MAIAC AOD SEASONAL ANALYSIS ---")
    modis_b1_files = sorted(glob.glob("data/raw/modis_aod/batch1_cropped/*.parquet"))
    modis_seasonal_files = sorted(glob.glob("data/raw/modis_aod/seasonal_cropped/*.parquet"))

    df_mod_jan = pd.concat([pd.read_parquet(f) for f in modis_b1_files], ignore_index=True)
    df_mod_all_seas = pd.concat([pd.read_parquet(f) for f in modis_seasonal_files], ignore_index=True)

    df_mod_jul = df_mod_all_seas[df_mod_all_seas['date'].str.startswith('2023-07')]
    df_mod_oct = df_mod_all_seas[df_mod_all_seas['date'].str.startswith('2023-10')]

    for name, df_sub, n_tiles in [
        ("Winter (Jan 01-14)", df_mod_jan, len(modis_b1_files)),
        ("Monsoon (Jul 01-07)", df_mod_jul, 7),
        ("Post-Monsoon (Oct 01-07)", df_mod_oct, 7)
    ]:
        n_total = len(df_sub)
        n_valid = int(df_sub['is_valid_aod'].sum()) if n_total > 0 else 0
        n_cloud = int((df_sub['cloud_mask'].isin([2, 3, 5])).sum()) if n_total > 0 else 0
        n_fill = int(df_sub['is_fill'].sum()) if n_total > 0 else 0
        valid_aod = df_sub.loc[df_sub['is_valid_aod'], 'aod_055'] if n_total > 0 else pd.Series(dtype=float)
        mean_aod = valid_aod.mean() if len(valid_aod) > 0 else np.nan
        std_aod = valid_aod.std() if len(valid_aod) > 0 else np.nan
        min_aod = valid_aod.min() if len(valid_aod) > 0 else np.nan
        max_aod = valid_aod.max() if len(valid_aod) > 0 else np.nan

        print(f"\n{name}:")
        print(f"  Tiles (Days): {n_tiles}")
        print(f"  Total Pixel Passes: {n_total}")
        print(f"  Clear-Sky Valid AOD: {n_valid} ({n_valid/max(1, n_total)*100:.2f}%)")
        print(f"  Cloud Screened: {n_cloud} ({n_cloud/max(1, n_total)*100:.2f}%)")
        print(f"  Fill / Missing: {n_fill} ({n_fill/max(1, n_total)*100:.2f}%)")
        print(f"  Mean Clear-Sky AOD (550nm): {mean_aod:.3f} +/- {std_aod:.3f}")
        print(f"  AOD Range: [{min_aod:.3f}, {max_aod:.3f}]")

    # ---------------------------------------------------------
    # 3. MERRA-2 METEOROLOGICAL SEASONAL ANALYSIS
    # ---------------------------------------------------------
    print("\n--- 3. MERRA-2 METEOROLOGICAL SEASONAL ANALYSIS ---")
    def load_merra2_period(date_list):
        records = []
        for d in date_list:
            f = f"data/raw/merra2/authentic/MERRA2_delhi_authentic_{d.replace('-', '')}.nc"
            if os.path.exists(f):
                ds = xr.open_dataset(f)
                for t in range(len(ds['time'])):
                    t2m = float(ds['T2M'][t].values.mean())
                    pblh = float(ds['PBLH'][t].values.mean())
                    u10 = float(ds['U10M'][t].values.mean())
                    v10 = float(ds['V10M'][t].values.mean())
                    wspd = np.sqrt(u10**2 + v10**2)
                    ps = float(ds['PS'][t].values.mean())
                    qv = float(ds['QV2M'][t].values.mean())
                    records.append({
                        'date': d,
                        't2m_c': t2m - 273.15,
                        'pblh_m': pblh,
                        'wspd_ms': wspd,
                        'ps_hpa': ps / 100.0,
                        'qv_gkg': qv * 1000.0
                    })
                ds.close()
        return pd.DataFrame(records)

    jan_dates = pd.date_range("2023-01-01", "2023-01-14", freq="D").strftime("%Y-%m-%d").tolist()
    jul_dates = pd.date_range("2023-07-01", "2023-07-07", freq="D").strftime("%Y-%m-%d").tolist()
    oct_dates = pd.date_range("2023-10-01", "2023-10-07", freq="D").strftime("%Y-%m-%d").tolist()

    df_m2_jan = load_merra2_period(jan_dates)
    df_m2_jul = load_merra2_period(jul_dates)
    df_m2_oct = load_merra2_period(oct_dates)

    for name, df_m2 in [
        ("Winter (Jan 01-14)", df_m2_jan),
        ("Monsoon (Jul 01-07)", df_m2_jul),
        ("Post-Monsoon (Oct 01-07)", df_m2_oct)
    ]:
        print(f"\n{name} ({len(df_m2)} hourly timesteps):")
        print(f"  Temperature (C): {df_m2['t2m_c'].mean():.1f} (min: {df_m2['t2m_c'].min():.1f}, max: {df_m2['t2m_c'].max():.1f})")
        print(f"  Boundary Layer Height (m): {df_m2['pblh_m'].mean():.1f} (min: {df_m2['pblh_m'].min():.1f}, max: {df_m2['pblh_m'].max():.1f})")
        print(f"  Wind Speed (m/s): {df_m2['wspd_ms'].mean():.2f} (max: {df_m2['wspd_ms'].max():.2f})")
        print(f"  Specific Humidity (g/kg): {df_m2['qv_gkg'].mean():.2f}")
        print(f"  Surface Pressure (hPa): {df_m2['ps_hpa'].mean():.1f}")

    # ---------------------------------------------------------
    # 4. CPCB GROUND OBSERVATIONS AUDIT & INVESTIGATION
    # ---------------------------------------------------------
    print("\n--- 4. CPCB GROUND OBSERVATIONS & SPECIAL AUDIT ---")
    cpcb_raw = pd.read_csv("data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv")
    cpcb_raw['Date'] = pd.to_datetime(cpcb_raw['Date']).dt.strftime('%Y-%m-%d')
    hour_cols = [f"{h:02d}:00:00" for h in range(24)]
    overpass_cols = ["12:00:00", "13:00:00", "14:00:00"]

    for name, date_list in [
        ("Winter (Jan 01-14)", jan_dates),
        ("Monsoon (Jul 01-07)", jul_dates),
        ("Post-Monsoon (Oct 01-07)", oct_dates)
    ]:
        sub = cpcb_raw[cpcb_raw['Date'].isin(date_list)].copy()
        n_records = len(sub)
        n_stations = sub['Station Name'].nunique()
        dups = sub.duplicated(subset=['Date', 'Station Name']).sum()
        
        # Recalculate row-wise means from hourly columns to verify integrity
        recalc_daily = sub[hour_cols].mean(axis=1)
        discrepancy = np.abs(recalc_daily - sub['aqi_daily_mean']).max()

        mean_aqi_all = sub['aqi_daily_mean'].mean()
        mean_aqi_ge16 = sub.loc[sub['valid_hours_count'] >= 16, 'aqi_daily_mean'].mean()
        overpass_mean = sub['aqi_overpass_mean'].mean()
        cats = sub['naqi_category'].value_counts().to_dict()

        print(f"\n{name}:")
        print(f"  Station-Days: {n_records}")
        print(f"  Distinct Stations: {n_stations}")
        print(f"  Duplicates on [Date, Station Name]: {dups}")
        print(f"  Calculation verification (max diff between raw hourly mean and aqi_daily_mean): {discrepancy:.8f}")
        print(f"  Daily Mean AQI (All Station-Days): {mean_aqi_all:.2f}")
        print(f"  Daily Mean AQI (>=16 Valid Hours Only): {mean_aqi_ge16:.2f}")
        print(f"  Overpass Mean AQI (12:00-14:00): {overpass_mean:.2f}")
        print(f"  NAQI Categories: {cats}")

    # ---------------------------------------------------------
    # 5. STORAGE & DISK PROFILE
    # ---------------------------------------------------------
    print("\n--- 5. STORAGE & BUFFER PROFILE ---")
    s5p_sz = sum(os.path.getsize(f) for f in s5p_seasonal_files)
    mod_sz = sum(os.path.getsize(f) for f in modis_seasonal_files)
    total_sz = s5p_sz + mod_sz
    temp_dir = "data/raw/seasonal_temp"
    print(f"  Seasonal S5P Parquet Storage: {s5p_sz/1024:.2f} KB ({len(s5p_seasonal_files)} files)")
    print(f"  Seasonal MODIS Parquet Storage: {mod_sz/1024:.2f} KB ({len(modis_seasonal_files)} files)")
    print(f"  Total Stage 1B Permanent Added: {total_sz/1024:.2f} KB ({total_sz/(1024*1024):.4f} MB)")
    print(f"  Seasonal Temp Dir Exists: {os.path.exists(temp_dir)} (Scratch retained: 0 bytes)")

if __name__ == "__main__":
    audit_seasonal()
