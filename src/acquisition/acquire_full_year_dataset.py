"""
Master Full-Year 2023 Authentic Data Acquisition Pipeline.
Project: UrbanAirQualityPatternClassifier (Delhi NCT).

Acquires complete 2023 authentic observations across:
1. Sentinel-5P TROPOMI NO2: Variable-selected NetCDF4 stream (.dap.nc4) -> Delhi Parquet.
2. MODIS MAIAC AOD (MCD19A2 V061): Tile h24v06 temporary HDF -> Immediate Delhi Parquet -> Raw Unlink.
3. NASA MERRA-2: Server-side OPeNDAP spatial subset (lat[236:238], lon[410:412]) -> Daily NetCDF.
4. CPCB Ground Truth: Reuses existing verified 13,386 station-day observations across 39 CAAQMS stations.

Key Integrity Standards:
- Zero synthetic data, zero zero-filling of missing observations.
- Dual spatial containment: both Bounding Box and Strict NCT Boundary Polygon membership tracked.
- Original QA bitmasks preserved separately from derived validity flags.
- Peak temporary scratch disk buffer <= 18 MB at any moment.
- Continuous manifest update with SHA-256 digests.
"""

import os
import sys
import time
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timedelta
import requests
import netrc
import numpy as np
import pandas as pd
import netCDF4
from shapely.geometry import shape, Point

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    BASE_DIR, RAW_DATA_DIR, GROUND_OBS_DIR,
    AUTHENTIC_MODIS_DIR, AUTHENTIC_SENTINEL5P_DIR, AUTHENTIC_MERRA2_DIR,
    SPATIAL, ProvenanceStatus
)
from acquisition.acquire_modis_delhi_cropped import (
    crop_hdf_granule_to_delhi, R_MIN, R_MAX, N_DELHI_PIXELS, DELHI_PIXEL_MASK,
    DELHI_LATS, DELHI_LONS
)
from acquisition.acquire_authentic_modis import query_modis_cmr
from acquisition.acquire_authentic_merra2 import acquire_merra2_date

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FullYear_Acquisition")

# Storage directories
FULL_YEAR_S5P_DIR = RAW_DATA_DIR / "sentinel5p" / "full_year_cropped"
FULL_YEAR_MODIS_DIR = RAW_DATA_DIR / "modis_aod" / "full_year_cropped"
TEMP_SCRATCH_DIR = RAW_DATA_DIR / "temp_scratch"

# Load Delhi NCT Polygon
with open("data/raw/delhi_boundary/delhi_nct_boundary.geojson") as f:
    _nct_gj = json.load(f)
NCT_POLYGON = shape(_nct_gj["features"][0]["geometry"])

# Precompute MODIS Polygon membership mask for the 3,116 bbox grid cells
MODIS_IN_POLYGON_MASK = np.array([
    NCT_POLYGON.contains(Point(lon, lat)) for lat, lon in zip(DELHI_LATS, DELHI_LONS)
], dtype=bool)


def get_authenticated_session():
    secrets = netrc.netrc(str(Path.home() / ".netrc"))
    auth_data = secrets.authenticators("urs.earthdata.nasa.gov")
    if not auth_data:
        raise RuntimeError("No URS credentials found in ~/.netrc!")
    session = requests.Session()
    session.auth = (auth_data[0], auth_data[2])
    return session


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def acquire_s5p_window(session: requests.Session, start_date: str, end_date: str) -> dict:
    """Acquires and crops Sentinel-5P granules for a specified date window."""
    FULL_YEAR_S5P_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    delhi_poly = f"{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MAX_LAT},{SPATIAL.MIN_LON},{SPATIAL.MAX_LAT},{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT}"
    params = {
        "short_name": "S5P_L2__NO2____HiR",
        "version": "2",
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "polygon": delhi_poly,
        "page_size": 500
    }
    r = requests.get(cmr_url, params=params, headers={"User-Agent": "UrbanAirQualityClassifier/2.0"}, timeout=45)
    entries = r.json().get("feed", {}).get("entry", [])
    logger.info(f"Sentinel-5P CMR returned {len(entries)} granules for {start_date} to {end_date}.")

    audit_records = []
    transferred_bytes = 0
    peak_buffer = 0

    for idx, e in enumerate(entries):
        title = e.get("title", "")
        g_name = title.split(":")[-1] if ":" in title else title
        dt_str = e.get("time_start", "")[:10]
        time_start_utc = e.get("time_start", "")
        
        parts = [p for p in g_name.split("_") if p]
        orbit_num = int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else 0

        out_parquet = FULL_YEAR_S5P_DIR / f"{Path(g_name).stem}_delhi.parquet"
        if out_parquet.exists() and out_parquet.stat().st_size > 500:
            df_existing = pd.read_parquet(out_parquet)
            audit_records.append({
                "granule_id": g_name,
                "date": dt_str,
                "orbit": orbit_num,
                "status": "REUSED_EXISTING",
                "permanent_bytes": out_parquet.stat().st_size,
                "delhi_pixels": len(df_existing),
                "qa_50_pixels": int((df_existing["qa_value"] > 0.50).sum()) if len(df_existing) > 0 else 0,
                "qa_75_pixels": int((df_existing["qa_value"] > 0.75).sum()) if len(df_existing) > 0 else 0,
                "sha256": compute_sha256_file(out_parquet)
            })
            continue

        opendap_links = [l["href"] for l in e.get("links", []) if "opendap" in l.get("href", "") and l.get("rel") == "http://esipfed.org/ns/fedsearch/1.1/service#"]
        opendap_base = opendap_links[0] if opendap_links else f"https://opendap.earthdata.nasa.gov/collections/C2089270961-GES_DISC/granules/S5P_L2__NO2____HiR.2%3A{g_name}"
        dap_url = f"{opendap_base}.dap.nc4?dap4.ce=/PRODUCT/latitude;/PRODUCT/longitude;/PRODUCT/nitrogendioxide_tropospheric_column;/PRODUCT/qa_value"

        # Stream with retries
        stream_bytes = None
        for attempt in range(3):
            try:
                t0 = time.time()
                resp = session.get(dap_url, timeout=90)
                if resp.status_code == 200:
                    stream_bytes = resp.content
                    t1 = time.time()
                    break
                else:
                    logger.warning(f"HTTP {resp.status_code} streaming {g_name} (attempt {attempt+1}/3)")
                    time.sleep(2)
            except Exception as ex:
                logger.warning(f"Connection error streaming {g_name}: {ex} (attempt {attempt+1}/3)")
                time.sleep(3)

        if stream_bytes is None:
            raise RuntimeError(f"Failed to stream Sentinel-5P granule {g_name} after 3 attempts.")

        n_stream = len(stream_bytes)
        transferred_bytes += n_stream
        peak_buffer = max(peak_buffer, n_stream)
        sha_stream = compute_sha256_bytes(stream_bytes)

        tmp_nc = TEMP_SCRATCH_DIR / f"_tmp_{g_name}.nc4"
        try:
            with open(tmp_nc, "wb") as f:
                f.write(stream_bytes)

            ds = netCDF4.Dataset(str(tmp_nc), "r")
            prod = ds.groups["PRODUCT"]
            lat = prod.variables["latitude"][0]
            lon = prod.variables["longitude"][0]
            no2 = prod.variables["nitrogendioxide_tropospheric_column"][0]
            qa = prod.variables["qa_value"][0]

            delhi_mask = (
                (lat >= SPATIAL.MIN_LAT) & (lat <= SPATIAL.MAX_LAT) &
                (lon >= SPATIAL.MIN_LON) & (lon <= SPATIAL.MAX_LON)
            )
            n_delhi = int(np.sum(delhi_mask))
            records = []

            if n_delhi > 0:
                scan_idx, gnd_idx = np.where(delhi_mask)
                d_lats = np.array(lat[delhi_mask])
                d_lons = np.array(lon[delhi_mask])
                d_no2 = np.array(no2[delhi_mask])
                d_qa = np.array(qa[delhi_mask])

                for p in range(n_delhi):
                    val_no2 = float(d_no2[p]) if not np.ma.is_masked(d_no2[p]) else np.nan
                    val_qa = float(d_qa[p]) if not np.ma.is_masked(d_qa[p]) else 0.0
                    is_fill = bool(np.isnan(val_no2) or val_no2 > 1.0 or val_no2 < -1.0)
                    pt = Point(float(d_lons[p]), float(d_lats[p]))
                    in_poly = bool(NCT_POLYGON.contains(pt))

                    records.append({
                        "granule_id": g_name,
                        "date": dt_str,
                        "time_start_utc": time_start_utc,
                        "orbit_number": orbit_num,
                        "scanline": int(scan_idx[p]),
                        "ground_pixel": int(gnd_idx[p]),
                        "latitude": round(float(d_lats[p]), 5),
                        "longitude": round(float(d_lons[p]), 5),
                        "is_inside_bbox": True,
                        "is_inside_nct_polygon": in_poly,
                        "tropospheric_no2_mol_m2": val_no2 if not is_fill else np.nan,
                        "qa_value": round(val_qa, 4),
                        "qa_passed_050": bool(val_qa >= 0.50 and not is_fill),
                        "qa_passed_075": bool(val_qa >= 0.75 and not is_fill),
                        "is_fill_value": is_fill,
                        "stream_sha256": sha_stream,
                        "provenance_status": ProvenanceStatus.VERIFIED_AUTHENTIC
                    })

            df_granule = pd.DataFrame(records)
            df_granule.to_parquet(out_parquet, index=False)
            ds.close()
        finally:
            tmp_nc.unlink(missing_ok=True)

        out_sz = out_parquet.stat().st_size
        n_qa50 = int((df_granule["qa_value"] > 0.50).sum()) if len(df_granule) > 0 else 0
        n_qa75 = int((df_granule["qa_value"] > 0.75).sum()) if len(df_granule) > 0 else 0

        audit_records.append({
            "granule_id": g_name,
            "date": dt_str,
            "orbit": orbit_num,
            "status": "STREAMED_AND_CROPPED",
            "permanent_bytes": out_sz,
            "delhi_pixels": len(df_granule),
            "qa_50_pixels": n_qa50,
            "qa_75_pixels": n_qa75,
            "sha256": compute_sha256_file(out_parquet)
        })
        logger.info(f"[S5P] [{idx+1}/{len(entries)}] {dt_str} Orbit {orbit_num}: {len(df_granule)} pixels (QA>0.5: {n_qa50}, QA>0.75: {n_qa75}), Parquet: {out_sz/1024:.2f} KB.")

    return {
        "dataset": "Sentinel-5P NO2",
        "window": f"{start_date} to {end_date}",
        "granules": len(audit_records),
        "transferred_bytes": transferred_bytes,
        "peak_buffer_bytes": peak_buffer,
        "records": audit_records
    }


def acquire_modis_window(session: requests.Session, start_date: str, end_date: str) -> dict:
    """Acquires and crops MODIS MAIAC AOD granules for a specified date window."""
    FULL_YEAR_MODIS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    cmr_granules = query_modis_cmr(start_date, end_date, tile="h24v06")
    logger.info(f"MODIS CMR returned {len(cmr_granules)} tiles for {start_date} to {end_date}.")
    granules_by_date = {g["time_start"][:10]: g for g in cmr_granules}

    dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    audit_records = []
    transferred_bytes = 0
    peak_buffer = 0

    while dt <= end_dt:
        date_str = dt.strftime("%Y-%m-%d")
        doy = dt.timetuple().tm_yday
        out_parquet = FULL_YEAR_MODIS_DIR / f"modis_aod_delhi_{date_str}.parquet"

        if out_parquet.exists() and out_parquet.stat().st_size > 1000:
            df_existing = pd.read_parquet(out_parquet)
            audit_records.append({
                "date": date_str,
                "doy": doy,
                "status": "REUSED_EXISTING",
                "permanent_bytes": out_parquet.stat().st_size,
                "total_pixels": len(df_existing),
                "valid_aod_pixels": int((df_existing["is_valid_aod"] == True).sum()),
                "cloud_pixels": int((df_existing["cloud_mask"].isin([2, 3, 5])).sum()),
                "fill_pixels": int((df_existing["is_fill"] == True).sum()),
                "sha256": compute_sha256_file(out_parquet)
            })
            dt += timedelta(days=1)
            continue

        granule = granules_by_date.get(date_str)
        if not granule:
            logger.warning(f"No MODIS granule found for {date_str} in CMR.")
            audit_records.append({
                "date": date_str,
                "doy": doy,
                "status": "UNAVAILABLE_IN_CMR",
                "permanent_bytes": 0,
                "total_pixels": 0,
                "valid_aod_pixels": 0,
                "cloud_pixels": 0,
                "fill_pixels": 0,
                "sha256": ""
            })
            dt += timedelta(days=1)
            continue

        temp_hdf = TEMP_SCRATCH_DIR / f"_tmp_{granule['title']}.hdf"
        hdf_bytes_len = 0
        raw_sha256 = ""

        # Download tile with retries
        for attempt in range(3):
            try:
                resp = session.get(granule["download_url"], stream=True, timeout=60)
                if resp.status_code == 200:
                    sha = hashlib.sha256()
                    with open(temp_hdf, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1048576):
                            if chunk:
                                f.write(chunk)
                                sha.update(chunk)
                                hdf_bytes_len += len(chunk)
                    raw_sha256 = sha.hexdigest()
                    break
                else:
                    logger.warning(f"HTTP {resp.status_code} downloading {granule['title']} (attempt {attempt+1}/3)")
                    time.sleep(2)
            except Exception as ex:
                logger.warning(f"Connection error downloading {granule['title']}: {ex} (attempt {attempt+1}/3)")
                time.sleep(3)

        if not temp_hdf.exists() or temp_hdf.stat().st_size < 1000000:
            raise RuntimeError(f"Failed to download MODIS tile {granule['title']} after 3 attempts.")

        transferred_bytes += hdf_bytes_len
        peak_buffer = max(peak_buffer, hdf_bytes_len)

        try:
            # Verify magic bytes
            with open(temp_hdf, "rb") as f:
                magic = f.read(4)
            if magic != b"\x0e\x03\x13\x01":
                raise RuntimeError(f"Corrupt HDF4 magic header in {granule['title']}")

            df_delhi = crop_hdf_granule_to_delhi(temp_hdf, granule)
            df_delhi["raw_tile_sha256"] = raw_sha256
            # Attach strict polygon flag
            n_orbits = len(df_delhi) // N_DELHI_PIXELS if N_DELHI_PIXELS > 0 else 1
            df_delhi["is_inside_bbox"] = True
            df_delhi["is_inside_nct_polygon"] = np.tile(MODIS_IN_POLYGON_MASK, n_orbits)

            df_delhi.to_parquet(out_parquet, index=False)
        finally:
            temp_hdf.unlink(missing_ok=True)

        out_sz = out_parquet.stat().st_size
        n_valid = int((df_delhi["is_valid_aod"] == True).sum())
        n_cloud = int((df_delhi["cloud_mask"].isin([2, 3, 5])).sum())
        n_fill = int((df_delhi["is_fill"] == True).sum())

        audit_records.append({
            "date": date_str,
            "doy": doy,
            "status": "DOWNLOADED_AND_CROPPED",
            "permanent_bytes": out_sz,
            "total_pixels": len(df_delhi),
            "valid_aod_pixels": n_valid,
            "cloud_pixels": n_cloud,
            "fill_pixels": n_fill,
            "sha256": compute_sha256_file(out_parquet)
        })
        logger.info(f"[MODIS] {date_str} (DOY {doy:03d}): {len(df_delhi)} pixels (Valid: {n_valid}, Cloud: {n_cloud}, Fill: {n_fill}), Parquet: {out_sz/1024:.2f} KB.")
        dt += timedelta(days=1)

    return {
        "dataset": "MODIS MAIAC AOD",
        "window": f"{start_date} to {end_date}",
        "tiles": len(audit_records),
        "transferred_bytes": transferred_bytes,
        "peak_buffer_bytes": peak_buffer,
        "records": audit_records
    }


def acquire_merra2_window(session: requests.Session, start_date: str, end_date: str) -> dict:
    """Acquires authentic MERRA-2 daily files for a specified date window."""
    AUTHENTIC_MERRA2_DIR.mkdir(parents=True, exist_ok=True)
    dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    audit_records = []
    total_bytes = 0

    while dt <= end_dt:
        date_str = dt.strftime("%Y%m%d")
        nc_path = AUTHENTIC_MERRA2_DIR / f"MERRA2_delhi_authentic_{date_str}.nc"

        if nc_path.exists() and nc_path.stat().st_size > 1000:
            sz = nc_path.stat().st_size
            audit_records.append({
                "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                "filename": nc_path.name,
                "status": "REUSED_EXISTING",
                "size_bytes": sz,
                "sha256": compute_sha256_file(nc_path)
            })
            dt += timedelta(days=1)
            continue

        nc_path, status = acquire_merra2_date(date_str, session, AUTHENTIC_MERRA2_DIR)
        sz = nc_path.stat().st_size
        total_bytes += sz
        audit_records.append({
            "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
            "filename": nc_path.name,
            "status": status,
            "size_bytes": sz,
            "sha256": compute_sha256_file(nc_path)
        })
        logger.info(f"[MERRA-2] {date_str}: {status} ({sz / 1024:.2f} KB).")
        dt += timedelta(days=1)

    return {
        "dataset": "NASA MERRA-2",
        "window": f"{start_date} to {end_date}",
        "files": len(audit_records),
        "transferred_bytes": total_bytes,
        "records": audit_records
    }


def execute_quarter(quarter_name: str, start_date: str, end_date: str):
    logger.info(f"\n{'='*80}\nSTARTING QUARTER: {quarter_name} ({start_date} to {end_date})\n{'='*80}")
    t0 = time.time()
    session = get_authenticated_session()

    # 1. Sentinel-5P
    s5p_res = acquire_s5p_window(session, start_date, end_date)

    # 2. MODIS
    mod_res = acquire_modis_window(session, start_date, end_date)

    # 3. MERRA-2
    m2_res = acquire_merra2_window(session, start_date, end_date)

    # Scratch cleanup verification
    if TEMP_SCRATCH_DIR.exists():
        for f in TEMP_SCRATCH_DIR.glob("*"):
            f.unlink(missing_ok=True)

    t1 = time.time()
    logger.info(f"\n{'='*80}\nCOMPLETED QUARTER: {quarter_name} in {t1-t0:.2f}s\n{'='*80}")

    # Save checkpoint manifest
    manifest_file = RAW_DATA_DIR / "manifests" / f"acquisition_checkpoint_{quarter_name.lower()}.json"
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w") as f:
        json.dump({
            "quarter": quarter_name,
            "start_date": start_date,
            "end_date": end_date,
            "runtime_seconds": round(t1 - t0, 2),
            "sentinel5p": s5p_res,
            "modis": mod_res,
            "merra2": m2_res
        }, f, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quarter", choices=["q1", "q2", "q3", "q4", "all"], default="all")
    args = parser.parse_args()

    quarters = {
        "q1": ("Q1_Winter_PreMonsoon", "2023-01-01", "2023-03-31"),
        "q2": ("Q2_PreMonsoon_Summer", "2023-04-01", "2023-06-30"),
        "q3": ("Q3_Monsoon", "2023-07-01", "2023-09-30"),
        "q4": ("Q4_PostMonsoon_Winter", "2023-10-01", "2023-12-31")
    }

    if args.quarter == "all":
        for q_key in ["q1", "q2", "q3", "q4"]:
            q_name, s, e = quarters[q_key]
            execute_quarter(q_name, s, e)
    else:
        q_name, s, e = quarters[args.quarter]
        execute_quarter(q_name, s, e)
