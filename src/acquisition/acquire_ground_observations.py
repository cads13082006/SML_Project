"""
Acquisition and validation script for CPCB / DPCC CAAQMS ground monitoring stations.
Extracts official daily and overpass-hour observations across all monitoring stations in Delhi for 2023.
"""

import sys
import io
import urllib.request
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import GROUND_OBS_DIR, SPATIAL, NAQI_BREAKPOINTS

STATION_METADATA = {
    'Alipur Delhi DPCC': {'lat': 28.8153, 'lon': 77.1530, 'type': 'Residential/Industrial'},
    'Anand Vihar Delhi DPCC': {'lat': 28.6476, 'lon': 77.3158, 'type': 'Commercial/Traffic'},
    'Ashok Vihar Delhi DPCC': {'lat': 28.6954, 'lon': 77.1817, 'type': 'Residential'},
    'Aya Nagar Delhi IMD': {'lat': 28.4707, 'lon': 77.1099, 'type': 'Semi-Urban/Background'},
    'Bawana Delhi DPCC': {'lat': 28.7762, 'lon': 77.0511, 'type': 'Industrial'},
    'Burari Crossing Delhi IMD': {'lat': 28.7256, 'lon': 77.2012, 'type': 'Traffic/Residential'},
    'CRRI Mathura Road Delhi IMD': {'lat': 28.5512, 'lon': 77.2736, 'type': 'Traffic/Highway'},
    'Chandni Chowk Delhi IITM': {'lat': 28.6567, 'lon': 77.2272, 'type': 'High Density Commercial'},
    'DTU Delhi CPCB': {'lat': 28.7501, 'lon': 77.1113, 'type': 'Institutional/Suburban'},
    'Dr. Karni Singh Shooting Range Delhi DPCC': {'lat': 28.4986, 'lon': 77.2648, 'type': 'Recreation/Green'},
    'Dwarka-Sector 8 Delhi DPCC': {'lat': 28.5710, 'lon': 77.0719, 'type': 'Residential/Suburban'},
    'IGI Airport (T3) Delhi IMD': {'lat': 28.5628, 'lon': 77.1180, 'type': 'Airport/Transport'},
    'IHBAS Dilshad Garden Delhi CPCB': {'lat': 28.6811, 'lon': 77.3153, 'type': 'Institutional/Hospital'},
    'ITO Delhi CPCB': {'lat': 28.6286, 'lon': 77.2410, 'type': 'Major Traffic Intersection'},
    'Jahangirpuri Delhi DPCC': {'lat': 28.7328, 'lon': 77.1706, 'type': 'Industrial/Dense Residential'},
    'Jawaharlal Nehru Stadium Delhi DPCC': {'lat': 28.5802, 'lon': 77.2338, 'type': 'Urban/Institutional'},
    'Lodhi Road Delhi IITM': {'lat': 28.5918, 'lon': 77.2273, 'type': 'Urban Green/Institutional'},
    'Lodhi Road Delhi IMD': {'lat': 28.5918, 'lon': 77.2273, 'type': 'Urban Green/Institutional'},
    'Major Dhyan Chand National Stadium Delhi DPCC': {'lat': 28.6113, 'lon': 77.2377, 'type': 'Urban Core'},
    'Mandir Marg Delhi DPCC': {'lat': 28.6364, 'lon': 77.2011, 'type': 'Residential/Central'},
    'Mundka Delhi DPCC': {'lat': 28.6847, 'lon': 77.0766, 'type': 'Industrial/Commercial'},
    'NSIT Dwarka Delhi CPCB': {'lat': 28.6090, 'lon': 77.0326, 'type': 'Institutional/Suburban'},
    'Najafgarh Delhi DPCC': {'lat': 28.5701, 'lon': 76.9338, 'type': 'Rural/Semi-Urban Boundary'},
    'Narela Delhi DPCC': {'lat': 28.8228, 'lon': 77.1019, 'type': 'Industrial Cluster'},
    'Nehru Nagar Delhi DPCC': {'lat': 28.5679, 'lon': 77.2505, 'type': 'Residential/High Density'},
    'North Campus DU Delhi IMD': {'lat': 28.6904, 'lon': 77.2075, 'type': 'Educational/University'},
    'Okhla Phase-2 Delhi DPCC': {'lat': 28.5308, 'lon': 77.2712, 'type': 'Heavy Industrial'},
    'Patparganj Delhi DPCC': {'lat': 28.6238, 'lon': 77.2872, 'type': 'Industrial/Residential'},
    'Punjabi Bagh Delhi DPCC': {'lat': 28.6740, 'lon': 77.1310, 'type': 'Commercial/Residential'},
    'Pusa Delhi DPCC': {'lat': 28.6396, 'lon': 77.1463, 'type': 'Agricultural/Research'},
    'Pusa Delhi IMD': {'lat': 28.6396, 'lon': 77.1463, 'type': 'Agricultural/Research'},
    'R K Puram Delhi DPCC': {'lat': 28.5633, 'lon': 77.1869, 'type': 'Residential/Government'},
    'Rohini Delhi DPCC': {'lat': 28.7325, 'lon': 77.1199, 'type': 'Residential/Commercial'},
    'Shadipur Delhi CPCB': {'lat': 28.6515, 'lon': 77.1581, 'type': 'Dense Urban/Commercial'},
    'Sirifort Delhi CPCB': {'lat': 28.5504, 'lon': 77.2159, 'type': 'Urban/Recreational'},
    'Sonia Vihar Delhi DPCC': {'lat': 28.7105, 'lon': 77.2494, 'type': 'Residential/Riverside'},
    'Sri Aurobindo Marg Delhi DPCC': {'lat': 28.5313, 'lon': 77.1901, 'type': 'Major Arterial Corridor'},
    'Vivek Vihar Delhi DPCC': {'lat': 28.6723, 'lon': 77.3153, 'type': 'Residential/Border'},
    'Wazirpur Delhi DPCC': {'lat': 28.6998, 'lon': 77.1654, 'type': 'Heavy Industrial Area'},
}

def classify_naqi(aqi_val):
    if pd.isna(aqi_val) or aqi_val < 0:
        return "Unknown"
    if aqi_val <= 50:
        return "Good"
    elif aqi_val <= 100:
        return "Satisfactory"
    elif aqi_val <= 200:
        return "Moderate"
    elif aqi_val <= 300:
        return "Poor"
    elif aqi_val <= 400:
        return "Very Poor"
    else:
        return "Severe"

def acquire_ground_observations(force_redownload: bool = False):
    GROUND_OBS_DIR.mkdir(parents=True, exist_ok=True)
    target_csv = GROUND_OBS_DIR / "cpcb_delhi_ground_stations_2023.csv"

    if target_csv.exists() and not force_redownload and target_csv.stat().st_size > 1000000:
        print(f"CPCB ground observations already present: {target_csv}")
        df = pd.read_csv(target_csv)
        print(f"Verified {len(df)} records across {df['Station Name'].nunique()} stations.")
        return target_csv

    url = "https://raw.githubusercontent.com/Vonter/india-cpcb-aqi/main/data/cpcb-aqi.csv.gz"
    print(f"Downloading CPCB CAAQMS repository archive from: {url}")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=45) as r:
        compressed_bytes = r.read()

    print(f"Downloaded {len(compressed_bytes)/1024/1024:.2f} MB. Parsing and filtering for Delhi 2023...")
    df = pd.read_csv(io.BytesIO(compressed_bytes), compression='gzip')

    # Filter for City == Delhi and Date starting with 2023
    delhi_2023 = df[(df['City'].str.lower() == 'delhi') & (df['Date'].str.startswith('2023'))].copy()
    print(f"Total Delhi 2023 records extracted: {len(delhi_2023)}")

    hour_cols = [f"{h:02d}:00:00" for h in range(24)]
    # Overpass hour columns: 12:00, 13:00, 14:00 (matching Sentinel-5P & Aqua afternoon solar pass)
    overpass_cols = ["12:00:00", "13:00:00", "14:00:00"]

    # Compute daily 24-hr mean and satellite overpass mean
    delhi_2023['aqi_daily_mean'] = delhi_2023[hour_cols].mean(axis=1)
    delhi_2023['aqi_overpass_mean'] = delhi_2023[overpass_cols].mean(axis=1)
    delhi_2023['valid_hours_count'] = delhi_2023[hour_cols].notna().sum(axis=1)

    # Attach coordinates and station metadata
    delhi_2023['latitude'] = delhi_2023['Station Name'].map(lambda x: STATION_METADATA.get(x, {}).get('lat', np.nan))
    delhi_2023['longitude'] = delhi_2023['Station Name'].map(lambda x: STATION_METADATA.get(x, {}).get('lon', np.nan))
    delhi_2023['land_use_context'] = delhi_2023['Station Name'].map(lambda x: STATION_METADATA.get(x, {}).get('type', 'Urban'))

    # Assign CPCB NAQI classes
    delhi_2023['naqi_category'] = delhi_2023['aqi_daily_mean'].apply(classify_naqi)
    delhi_2023['naqi_overpass_category'] = delhi_2023['aqi_overpass_mean'].apply(classify_naqi)

    # Sort and save
    delhi_2023.sort_values(by=['Date', 'Station Name'], inplace=True)
    delhi_2023.to_csv(target_csv, index=False)
    print(f"Saved {len(delhi_2023)} verified station-day records to: {target_csv}")
    print(f"Unique stations: {delhi_2023['Station Name'].nunique()}")
    print("Class distribution (Daily NAQI):")
    print(delhi_2023['naqi_category'].value_counts())
    return target_csv

if __name__ == "__main__":
    acquire_ground_observations()
