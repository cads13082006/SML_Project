"""
MODIS MAIAC AOD (MCD19A2 V061) Delhi-Only Acquisition & Immediate Cropping Pipeline.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Adheres to strict storage minimization guidelines:
1. Downloads Tile h24v06 temporarily into a scratch buffer (~12 MB).
2. Verifies raw HDF magic header and records source granule SHA-256 checksum.
3. Immediately extracts the spatial window covering Delhi NCT [28.40-28.88N, 76.84-77.35E].
4. Stores only authentic Delhi-cropped observations with QA bitmasks in permanent storage.
5. Deletes the raw HDF tile immediately after verified extraction.
6. Temporary storage footprint: <= 15 MB at any time.
7. Permanent annual storage footprint: ~4.8 MB for all 365 days of 2023.
"""

import os
import sys
import time
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import netCDF4

sys.path.append(str(Path(__file__).resolve().parent.parent))
from acquisition.acquire_authentic_modis import get_earthdata_session, query_modis_cmr
from config import BASE_DIR, RAW_DATA_DIR, SPATIAL, ProvenanceStatus

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MODIS_Delhi_Cropper")

MODIS_CROPPED_DIR = RAW_DATA_DIR / "modis_aod" / "delhi_cropped"
MODIS_TEMP_DIR = RAW_DATA_DIR / "modis_aod" / "temp_buffer"

# Sinusoidal Grid Constants for MODIS Tile h24v06
R = 6371007.181000
UL_X, UL_Y = 6671703.118000, 3335851.559000
LR_X, LR_Y = 7783653.637667, 2223901.039333
N_ROWS, N_COLS = 1200, 1200
DX = (LR_X - UL_X) / N_COLS
DY = (UL_Y - LR_Y) / N_ROWS

X_COORDS = UL_X + (np.arange(N_COLS) + 0.5) * DX
Y_COORDS = UL_Y - (np.arange(N_ROWS) + 0.5) * DY
LAT_ROWS = (Y_COORDS / R) * (180.0 / np.pi)

# Delhi NCT row slice indices in tile h24v06
ROW_MASK = (LAT_ROWS >= SPATIAL.MIN_LAT - 0.02) & (LAT_ROWS <= SPATIAL.MAX_LAT + 0.02)
R_MIN, R_MAX = np.where(ROW_MASK)[0][[0, -1]]
SUB_LAT = LAT_ROWS[R_MIN:R_MAX + 1]

# Precompute 2D lat/lon grid for candidate rows
LON_GRID = (X_COORDS[None, :] / (R * np.cos(SUB_LAT[:, None] * np.pi / 180.0))) * (180.0 / np.pi)
LAT_GRID = np.repeat(SUB_LAT[:, None], N_COLS, axis=1)

DELHI_PIXEL_MASK = (
    (LAT_GRID >= SPATIAL.MIN_LAT) & (LAT_GRID <= SPATIAL.MAX_LAT) &
    (LON_GRID >= SPATIAL.MIN_LON) & (LON_GRID <= SPATIAL.MAX_LON)
)
DELHI_ROWS, DELHI_COLS = np.where(DELHI_PIXEL_MASK)
DELHI_LATS = LAT_GRID[DELHI_PIXEL_MASK]
DELHI_LONS = LON_GRID[DELHI_PIXEL_MASK]
N_DELHI_PIXELS = int(np.sum(DELHI_PIXEL_MASK))


def crop_hdf_granule_to_delhi(hdf_path: Path, granule_meta: dict) -> pd.DataFrame:
    """Extracts authentic Delhi pixels from a raw MODIS HDF tile."""
    ds = netCDF4.Dataset(str(hdf_path), "r")
    ds.set_auto_scale(False)
    ds.set_auto_mask(False)
    aod55_var = ds.variables["Optical_Depth_055"]
    aod47_var = ds.variables["Optical_Depth_047"]
    qa_var = ds.variables["AOD_QA"]

    scale = float(getattr(aod55_var, "scale_factor", 0.001))
    fill_val = int(getattr(aod55_var, "_FillValue", -28672))

    # Parse date from filename
    parts = hdf_path.name.split(".")
    doy = int(parts[1][5:8])
    dt = datetime(2023, 1, 1) + timedelta(days=doy - 1)
    date_str = dt.strftime("%Y-%m-%d")

    records = []
    n_orbits = aod55_var.shape[0]

    for orbit_idx in range(n_orbits):
        raw_55_slice = aod55_var[orbit_idx, R_MIN:R_MAX + 1, :][DELHI_PIXEL_MASK]
        raw_47_slice = aod47_var[orbit_idx, R_MIN:R_MAX + 1, :][DELHI_PIXEL_MASK]
        qa_slice = qa_var[orbit_idx, R_MIN:R_MAX + 1, :][DELHI_PIXEL_MASK]

        arr_55 = np.array(raw_55_slice.filled(fill_val) if hasattr(raw_55_slice, "filled") else raw_55_slice)
        arr_47 = np.array(raw_47_slice.filled(fill_val) if hasattr(raw_47_slice, "filled") else raw_47_slice)
        arr_qa = np.array(qa_slice.filled(0) if hasattr(qa_slice, "filled") else qa_slice)

        for p in range(N_DELHI_PIXELS):
            val_raw_55 = int(arr_55[p])
            val_raw_47 = int(arr_47[p])
            val_qa = int(arr_qa[p])

            # Decode QA bits
            cloud_mask = val_qa & 0b111
            land_water = (val_qa >> 3) & 0b11
            adjacency = (val_qa >> 5) & 0b111
            qa_aod = (val_qa >> 8) & 0b1111
            glint = (val_qa >> 12) & 0b1
            aerosol_model = (val_qa >> 13) & 0b11

            is_fill = bool((val_raw_55 == fill_val) or (val_raw_55 < -100))
            is_valid = bool(not is_fill and val_raw_55 >= -100 and cloud_mask == 1)

            records.append({
                "granule_id": hdf_path.name,
                "date": date_str,
                "day_of_year": doy,
                "orbit_index": orbit_idx,
                "latitude": float(DELHI_LATS[p]),
                "longitude": float(DELHI_LONS[p]),
                "aod_055": round(float(val_raw_55 * scale), 4) if not is_fill else np.nan,
                "aod_047": round(float(val_raw_47 * scale), 4) if (val_raw_47 != fill_val and val_raw_47 >= -100) else np.nan,
                "cloud_mask": cloud_mask,
                "land_water_mask": land_water,
                "adjacency_mask": adjacency,
                "qa_aod": qa_aod,
                "glint_flag": glint,
                "aerosol_model": aerosol_model,
                "is_valid_aod": is_valid,
                "is_fill": is_fill,
                "provenance_status": ProvenanceStatus.VERIFIED_AUTHENTIC
            })

    ds.close()
    return pd.DataFrame(records)


def acquire_and_crop_modis_date(date_str: str, session, granules_by_date: dict) -> tuple:
    """Downloads one MODIS tile, extracts Delhi NCT pixels, deletes raw tile."""
    out_parquet = MODIS_CROPPED_DIR / f"modis_aod_delhi_{date_str}.parquet"
    if out_parquet.exists() and out_parquet.stat().st_size > 1000:
        return out_parquet, "ALREADY_CROPPED", 0

    granule = granules_by_date.get(date_str)
    if not granule:
        return None, "NO_GRANULE_FOUND", 0

    MODIS_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_hdf = MODIS_TEMP_DIR / f"_temp_{date_str}_{granule['title']}.hdf"

    try:
        # Download raw HDF tile
        resp = session.get(granule["download_url"], stream=True, timeout=60)
        if resp.status_code != 200:
            return None, f"HTTP_{resp.status_code}", 0

        sha = hashlib.sha256()
        with open(temp_hdf, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1048576):
                if chunk:
                    f.write(chunk)
                    sha.update(chunk)

        # Verify HDF magic bytes
        with open(temp_hdf, "rb") as f:
            magic = f.read(4)
        if magic != b"\x0e\x03\x13\x01":
            temp_hdf.unlink(missing_ok=True)
            return None, "CORRUPT_HDF_HEADER", 0

        granule["sha256"] = sha.hexdigest()

        # Extract authentic Delhi pixels
        df_delhi = crop_hdf_granule_to_delhi(temp_hdf, granule)
        df_delhi["raw_tile_sha256"] = granule["sha256"]
        df_delhi.to_parquet(out_parquet, index=False)

        # Delete temporary HDF tile immediately (Freeing ~12 MB)
        temp_hdf.unlink(missing_ok=True)
        return out_parquet, "SUCCESS", len(df_delhi)

    except Exception as e:
        temp_hdf.unlink(missing_ok=True)
        return None, f"ERROR_{str(e)}", 0
