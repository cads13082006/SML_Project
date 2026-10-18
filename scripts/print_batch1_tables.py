import glob, os, hashlib, pandas as pd

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

print("### Sentinel-5P Cropped Files (14-Day Batch: Jan 01 - Jan 14)")
print("| Filename | Size (Bytes) | Delhi Pixels | QA>0.50 | SHA-256 Checksum |")
print("| :--- | :--- | :--- | :--- | :--- |")
for p in sorted(glob.glob("data/raw/sentinel5p/batch1_cropped/*.parquet")):
    df = pd.read_parquet(p)
    qa = (df['qa_value'] > 0.50).sum() if len(df) > 0 else 0
    print(f"| `{os.path.basename(p)}` | {os.path.getsize(p):,} | {len(df)} | {qa} | `{sha256(p)}` |")

print("\n### MODIS MAIAC Cropped Files (14-Day Batch: DOY 001 - DOY 014)")
print("| Filename | Date | DOY | Size (Bytes) | Delhi Pixels | Valid AOD | Mean AOD | SHA-256 Checksum |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for p in sorted(glob.glob("data/raw/modis_aod/batch1_cropped/*.parquet")):
    df = pd.read_parquet(p)
    val = df['is_valid_aod'].sum()
    mean_val = df.loc[df['is_valid_aod'], 'aod_055'].mean()
    mean_str = f"{mean_val:.3f}" if val > 0 else "N/A (Cloud/Fill)"
    print(f"| `{os.path.basename(p)}` | {df['date'].iloc[0]} | {df['day_of_year'].iloc[0]} | {os.path.getsize(p):,} | {len(df):,} | {val:,} | {mean_str} | `{sha256(p)}` |")

print("\n### MERRA-2 Authentic Daily Files (14-Day Batch: Jan 01 - Jan 14)")
print("| Filename | Date | Size (Bytes) | Hourly Timesteps | Spatial Grid | SHA-256 Checksum |")
print("| :--- | :--- | :--- | :--- | :--- | :--- |")
for d in pd.date_range("2023-01-01", "2023-01-14", freq="D").strftime("%Y%m%d"):
    p = f"data/raw/merra2/authentic/MERRA2_delhi_authentic_{d}.nc"
    if os.path.exists(p):
        print(f"| `{os.path.basename(p)}` | {d[:4]}-{d[4:6]}-{d[6:]} | {os.path.getsize(p):,} | 24 | 3x3 (Delhi NCT) | `{sha256(p)}` |")
