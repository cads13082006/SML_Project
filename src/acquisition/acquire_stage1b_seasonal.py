"""
Stage 1B: Controlled Seasonal Validation Acquisition & Audit.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Target Windows:
- Monsoon: 2023-07-01 to 2023-07-07 (7 calendar days, DOY 182-188)
- Post-Monsoon: 2023-10-01 to 2023-10-07 (7 calendar days, DOY 274-280)

Strict Scientific Standards:
- Stream-crop architecture: single-granule processing, peak buffer <= 17.52 MB.
- Immediate raw scratch deletion.
- Zero synthetic data, zero zero-filling of missing observations.
- Absolute numerical fidelity to authentic raw source values.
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

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    BASE_DIR, RAW_DATA_DIR, GROUND_OBS_DIR,
    AUTHENTIC_MODIS_DIR, AUTHENTIC_SENTINEL5P_DIR, AUTHENTIC_MERRA2_DIR,
    SPATIAL, ProvenanceStatus
)
from acquisition.acquire_modis_delhi_cropped import (
    crop_hdf_granule_to_delhi, R_MIN, R_MAX, N_DELHI_PIXELS, DELHI_PIXEL_MASK
)
from acquisition.acquire_authentic_modis import query_modis_cmr
from acquisition.acquire_authentic_merra2 import acquire_merra2_date

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage1B_Seasonal_Acquisition")

# Storage directories
SEASONAL_TEMP_DIR = RAW_DATA_DIR / "seasonal_temp"
SEASONAL_S5P_DIR = RAW_DATA_DIR / "sentinel5p" / "seasonal_cropped"
SEASONAL_MODIS_DIR = RAW_DATA_DIR / "modis_aod" / "seasonal_cropped"


def get_authenticated_session():
    """Initializes authenticated requests session using ~/.netrc."""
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


def acquire_seasonal_sentinel5p(session: requests.Session, windows: list) -> tuple:
    """
    Acquires and crops Sentinel-5P granules for specified seasonal windows.
    Streams via .dap.nc4 variable subset, crops to Delhi, and deletes temporary stream buffer.
    """
    logger.info("Starting Stage 1B Sentinel-5P seasonal acquisition...")
    SEASONAL_S5P_DIR.mkdir(parents=True, exist_ok=True)
    SEASONAL_TEMP_DIR.mkdir(parents=True, exist_ok=True)

    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    delhi_poly = f"{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MAX_LAT},{SPATIAL.MIN_LON},{SPATIAL.MAX_LAT},{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT}"

    granule_audit = []
    total_transferred_bytes = 0
    peak_temp_buffer_bytes = 0
    all_cropped_dfs = []

    for season_name, start_date, end_date in windows:
        logger.info(f"\n--- Sentinel-5P: Querying CMR for {season_name} ({start_date} to {end_date}) ---")
        params = {
            "short_name": "S5P_L2__NO2____HiR",
            "version": "2",
            "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
            "polygon": delhi_poly,
            "page_size": 100
        }
        r = requests.get(cmr_url, params=params, headers={"User-Agent": "UrbanAirQualityClassifier/2.0"}, timeout=30)
        entries = r.json().get("feed", {}).get("entry", [])
        logger.info(f"CMR returned {len(entries)} granules for {season_name}.")

        for idx, e in enumerate(entries):
            title = e.get("title", "")
            g_name = title.split(":")[-1] if ":" in title else title
            dt_str = e.get("time_start", "")[:10]
            time_start_utc = e.get("time_start", "")
            parts = [p for p in g_name.split("_") if p]
            orbit_num = int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else 0

            out_parquet = SEASONAL_S5P_DIR / f"{Path(g_name).stem}_delhi.parquet"
            if out_parquet.exists() and out_parquet.stat().st_size > 500:
                logger.info(f"[{season_name}] [{idx+1}/{len(entries)}] Parquet already exists: {out_parquet.name}")
                df_granule = pd.read_parquet(out_parquet)
                all_cropped_dfs.append(df_granule)
                granule_audit.append({
                    "season": season_name,
                    "granule_id": g_name,
                    "date": dt_str,
                    "time_utc": time_start_utc,
                    "orbit": orbit_num,
                    "transferred_bytes": 0,
                    "permanent_parquet_bytes": out_parquet.stat().st_size,
                    "delhi_pixels": len(df_granule),
                    "valid_qa_050_pixels": int((df_granule["qa_passed_050"] == True).sum()) if len(df_granule) > 0 else 0,
                    "stream_sha256": df_granule["stream_sha256"].iloc[0] if len(df_granule) > 0 else ""
                })
                continue

            # Find official OPeNDAP link from CMR entry
            opendap_links = [l["href"] for l in e.get("links", []) if "opendap" in l.get("href", "") and l.get("rel") == "http://esipfed.org/ns/fedsearch/1.1/service#"]
            if opendap_links:
                opendap_base = opendap_links[0]
            else:
                opendap_base = f"https://opendap.earthdata.nasa.gov/collections/C2089270961-GES_DISC/granules/S5P_L2__NO2____HiR.2%3A{g_name}"
            
            dap_url = f"{opendap_base}.dap.nc4?dap4.ce=/PRODUCT/latitude;/PRODUCT/longitude;/PRODUCT/nitrogendioxide_tropospheric_column;/PRODUCT/qa_value"

            logger.info(f"[{season_name}] [{idx+1}/{len(entries)}] Streaming via .dap.nc4: {g_name}...")
            t0 = time.time()
            resp = session.get(dap_url, timeout=90)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code} streaming {g_name} from {dap_url}")
            t1 = time.time()

            stream_bytes = resp.content
            transferred_bytes = len(stream_bytes)
            total_transferred_bytes += transferred_bytes
            peak_temp_buffer_bytes = max(peak_temp_buffer_bytes, transferred_bytes)
            sha256_stream = compute_sha256_bytes(stream_bytes)
            logger.info(f" -> Transferred {transferred_bytes / 1024 / 1024:.2f} MB in {t1-t0:.2f}s.")

            tmp_path = SEASONAL_TEMP_DIR / f"_tmp_s5p_{g_name}.nc4"
            with open(tmp_path, "wb") as f:
                f.write(stream_bytes)

            ds = netCDF4.Dataset(str(tmp_path), "r")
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
            n_valid_qa = 0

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
                    qa_pass = bool(val_qa >= 0.50 and not is_fill)
                    if qa_pass:
                        n_valid_qa += 1

                    records.append({
                        "season": season_name,
                        "granule_id": g_name,
                        "date": dt_str,
                        "time_start_utc": time_start_utc,
                        "orbit_number": orbit_num,
                        "scanline": int(scan_idx[p]),
                        "ground_pixel": int(gnd_idx[p]),
                        "latitude": round(float(d_lats[p]), 5),
                        "longitude": round(float(d_lons[p]), 5),
                        "tropospheric_no2_mol_m2": val_no2 if not is_fill else np.nan,
                        "qa_value": round(val_qa, 4),
                        "qa_passed_050": qa_pass,
                        "qa_passed_075": bool(val_qa >= 0.75 and not is_fill),
                        "is_fill_value": is_fill,
                        "stream_sha256": sha256_stream,
                        "provenance_status": ProvenanceStatus.VERIFIED_AUTHENTIC
                    })

            df_granule = pd.DataFrame(records)
            df_granule.to_parquet(out_parquet, index=False)
            out_sz = out_parquet.stat().st_size
            all_cropped_dfs.append(df_granule)

            ds.close()
            tmp_path.unlink(missing_ok=True)

            granule_audit.append({
                "season": season_name,
                "granule_id": g_name,
                "date": dt_str,
                "time_utc": time_start_utc,
                "orbit": orbit_num,
                "transferred_bytes": transferred_bytes,
                "permanent_parquet_bytes": out_sz,
                "delhi_pixels": n_delhi,
                "valid_qa_050_pixels": n_valid_qa,
                "stream_sha256": sha256_stream
            })
            logger.info(f" -> Delhi pixels: {n_delhi} (QA>0.50: {n_valid_qa}), Cropped Parquet: {out_sz / 1024:.2f} KB, Buffer freed.")

    df_all_s5p = pd.concat(all_cropped_dfs, ignore_index=True) if all_cropped_dfs else pd.DataFrame()
    s5p_summary = {
        "dataset": "Sentinel-5P TROPOMI NO2 (Seasonal)",
        "granules_processed": len(granule_audit),
        "total_transferred_bytes": total_transferred_bytes,
        "peak_temp_buffer_bytes": peak_temp_buffer_bytes,
        "permanent_storage_bytes": sum(g["permanent_parquet_bytes"] for g in granule_audit),
        "total_delhi_pixels": len(df_all_s5p),
        "total_valid_qa_pixels": int((df_all_s5p["qa_passed_050"] == True).sum()) if len(df_all_s5p) > 0 else 0
    }
    return df_all_s5p, granule_audit, s5p_summary


def acquire_seasonal_modis(session: requests.Session, windows: list) -> tuple:
    """
    Acquires and crops MODIS MAIAC AOD granules for specified seasonal windows.
    Downloads raw HDF tile h24v06, crops to Delhi, and deletes raw tile immediately.
    """
    logger.info("Starting Stage 1B MODIS MAIAC AOD seasonal acquisition...")
    SEASONAL_MODIS_DIR.mkdir(parents=True, exist_ok=True)
    SEASONAL_TEMP_DIR.mkdir(parents=True, exist_ok=True)

    modis_audit = []
    total_transferred_bytes = 0
    peak_temp_buffer_bytes = 0
    all_cropped_dfs = []

    for season_name, start_date, end_date in windows:
        logger.info(f"\n--- MODIS: Querying CMR for {season_name} ({start_date} to {end_date}) ---")
        cmr_granules = query_modis_cmr(start_date, end_date, tile="h24v06")
        logger.info(f"CMR returned {len(cmr_granules)} granules for {season_name}.")

        granules_by_date = {g["time_start"][:10]: g for g in cmr_granules}

        dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")

        while dt <= end_dt:
            date_str = dt.strftime("%Y-%m-%d")
            doy = dt.timetuple().tm_yday
            out_parquet = SEASONAL_MODIS_DIR / f"modis_aod_delhi_{date_str}.parquet"

            if out_parquet.exists() and out_parquet.stat().st_size > 1000:
                logger.info(f"[{season_name}] Parquet already exists: {out_parquet.name}")
                df_delhi = pd.read_parquet(out_parquet)
                all_cropped_dfs.append(df_delhi)
                modis_audit.append({
                    "season": season_name,
                    "date": date_str,
                    "doy": doy,
                    "granule_title": df_delhi["granule_id"].iloc[0] if len(df_delhi) > 0 else "",
                    "transferred_bytes": 0,
                    "permanent_parquet_bytes": out_parquet.stat().st_size,
                    "total_pixels": len(df_delhi),
                    "valid_aod_pixels": int((df_delhi["is_valid_aod"] == True).sum()),
                    "cloud_screened_pixels": int((df_delhi["cloud_mask"].isin([2, 3, 5])).sum()),
                    "fill_pixels": int((df_delhi["is_fill"] == True).sum()),
                    "raw_sha256": df_delhi["raw_tile_sha256"].iloc[0] if "raw_tile_sha256" in df_delhi.columns else ""
                })
                dt += timedelta(days=1)
                continue

            granule = granules_by_date.get(date_str)
            if not granule:
                logger.warning(f"No MODIS granule found for {date_str} in CMR.")
                dt += timedelta(days=1)
                continue

            temp_hdf = SEASONAL_TEMP_DIR / f"_tmp_{granule['title']}.hdf"
            logger.info(f"[{season_name}] Downloading MODIS tile for {date_str}: {granule['title']}...")
            t0 = time.time()
            resp = session.get(granule["download_url"], stream=True, timeout=60)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code} downloading {granule['title']}")

            sha = hashlib.sha256()
            transferred_bytes = 0
            with open(temp_hdf, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1048576):
                    if chunk:
                        f.write(chunk)
                        sha.update(chunk)
                        transferred_bytes += len(chunk)

            t1 = time.time()
            total_transferred_bytes += transferred_bytes
            peak_temp_buffer_bytes = max(peak_temp_buffer_bytes, transferred_bytes)
            raw_sha256 = sha.hexdigest()
            logger.info(f" -> Downloaded {transferred_bytes / 1024 / 1024:.2f} MB in {t1-t0:.2f}s. Extracting Delhi...")

            with open(temp_hdf, "rb") as f:
                magic = f.read(4)
            if magic != b"\x0e\x03\x13\x01":
                temp_hdf.unlink(missing_ok=True)
                raise RuntimeError(f"Corrupt HDF4 magic header in {granule['title']}")

            df_delhi = crop_hdf_granule_to_delhi(temp_hdf, granule)
            temp_hdf.unlink(missing_ok=True)
            logger.info(f" -> Cropped Delhi pixels. Temporary HDF tile deleted.")

            df_delhi["season"] = season_name
            df_delhi["raw_tile_sha256"] = raw_sha256
            df_delhi.to_parquet(out_parquet, index=False)
            out_sz = out_parquet.stat().st_size
            all_cropped_dfs.append(df_delhi)

            n_valid = int((df_delhi["is_valid_aod"] == True).sum())
            n_cloud = int((df_delhi["cloud_mask"].isin([2, 3, 5])).sum())
            n_fill = int((df_delhi["is_fill"] == True).sum())

            modis_audit.append({
                "season": season_name,
                "date": date_str,
                "doy": doy,
                "granule_title": df_delhi["granule_id"].iloc[0] if len(df_delhi) > 0 else "",
                "transferred_bytes": transferred_bytes,
                "permanent_parquet_bytes": out_sz,
                "total_pixels": len(df_delhi),
                "valid_aod_pixels": n_valid,
                "cloud_screened_pixels": n_cloud,
                "fill_pixels": n_fill,
                "raw_sha256": raw_sha256
            })
            logger.info(f" -> {date_str} (DOY {doy:03d}): {len(df_delhi)} pixels (Valid: {n_valid}, Cloudy: {n_cloud}, Fill: {n_fill}), Parquet: {out_sz / 1024:.2f} KB.")
            dt += timedelta(days=1)

    df_all_modis = pd.concat(all_cropped_dfs, ignore_index=True) if all_cropped_dfs else pd.DataFrame()
    modis_summary = {
        "dataset": "MODIS MAIAC AOD (Seasonal)",
        "tiles_processed": len(modis_audit),
        "total_transferred_bytes": total_transferred_bytes,
        "peak_temp_buffer_bytes": peak_temp_buffer_bytes,
        "permanent_storage_bytes": sum(g["permanent_parquet_bytes"] for g in modis_audit),
        "total_pixel_passes": len(df_all_modis),
        "valid_clear_sky_pixels": int((df_all_modis["is_valid_aod"] == True).sum()) if len(df_all_modis) > 0 else 0,
        "cloud_screened_pixels": int((df_all_modis["cloud_mask"].isin([2, 3, 5])).sum()) if len(df_all_modis) > 0 else 0
    }
    return df_all_modis, modis_audit, modis_summary


def acquire_seasonal_merra2(session: requests.Session, windows: list) -> tuple:
    """
    Acquires authentic MERRA-2 daily files for specified seasonal windows via server-side spatial subset.
    """
    logger.info("Starting Stage 1B MERRA-2 seasonal acquisition...")
    merra2_audit = []
    total_bytes = 0

    for season_name, start_date, end_date in windows:
        dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")

        while dt <= end_dt:
            date_str = dt.strftime("%Y%m%d")
            nc_path, status = acquire_merra2_date(date_str, session, AUTHENTIC_MERRA2_DIR)
            sz = nc_path.stat().st_size
            total_bytes += sz
            sha = compute_sha256_file(nc_path)

            merra2_audit.append({
                "season": season_name,
                "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                "filename": nc_path.name,
                "status": status,
                "size_bytes": sz,
                "sha256": sha
            })
            logger.info(f"[{season_name}] MERRA-2 {date_str}: {status} ({sz / 1024:.2f} KB).")
            dt += timedelta(days=1)

    return merra2_audit, total_bytes


def main():
    windows = [
        ("Monsoon", "2023-07-01", "2023-07-07"),
        ("Post-Monsoon", "2023-10-01", "2023-10-07")
    ]

    t_start = time.time()
    session = get_authenticated_session()

    # 1. Sentinel-5P
    df_s5p, s5p_audit, s5p_sum = acquire_seasonal_sentinel5p(session, windows)

    # 2. MODIS MAIAC AOD
    df_modis, modis_audit, modis_sum = acquire_seasonal_modis(session, windows)

    # 3. MERRA-2
    merra2_audit, merra2_bytes = acquire_seasonal_merra2(session, windows)

    # 4. Clean up temporary directory
    if SEASONAL_TEMP_DIR.exists():
        for f in SEASONAL_TEMP_DIR.glob("*"):
            f.unlink(missing_ok=True)
        try:
            SEASONAL_TEMP_DIR.rmdir()
        except Exception:
            pass

    t_end = time.time()

    # Overall Summary
    total_transferred = s5p_sum["total_transferred_bytes"] + modis_sum["total_transferred_bytes"]
    peak_buffer = max(s5p_sum["peak_temp_buffer_bytes"], modis_sum["peak_temp_buffer_bytes"])
    permanent_storage = s5p_sum["permanent_storage_bytes"] + modis_sum["permanent_storage_bytes"]

    print("\n" + "=" * 80)
    print("STAGE 1B: SEASONAL VALIDATION ACQUISITION SUMMARY")
    print("=" * 80)
    print(f"Elapsed Time: {t_end - t_start:.2f} seconds")
    print(f"Total Network Transferred: {total_transferred / 1024 / 1024:.2f} MB")
    print(f"Peak Temporary Disk Buffer: {peak_buffer / 1024 / 1024:.2f} MB")
    print(f"Permanent Cropped Parquet Storage: {permanent_storage / 1024:.2f} KB ({permanent_storage / 1024 / 1024:.4f} MB)")
    print(f"Sentinel-5P Granules Processed: {s5p_sum['granules_processed']} (Delhi Pixels: {s5p_sum['total_delhi_pixels']}, QA>0.50: {s5p_sum['total_valid_qa_pixels']})")
    print(f"MODIS MAIAC Tiles Processed: {modis_sum['tiles_processed']} (Pixel Passes: {modis_sum['total_pixel_passes']}, Clear-sky Valid: {modis_sum['valid_clear_sky_pixels']})")
    print(f"MERRA-2 Daily Files Verified: {len(merra2_audit)} (Total NetCDF bytes: {merra2_bytes / 1024:.2f} KB)")
    print("=" * 80)

    # Save summary manifest
    manifest = {
        "stage": "Stage 1B Seasonal Validation",
        "timestamp": datetime.utcnow().isoformat(),
        "windows": windows,
        "sentinel5p": s5p_sum,
        "modis": modis_sum,
        "sentinel5p_granules": s5p_audit,
        "modis_tiles": modis_audit,
        "merra2_files": merra2_audit
    }
    with open("data/manifests/stage1b_seasonal_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest saved to data/manifests/stage1b_seasonal_manifest.json")


if __name__ == "__main__":
    main()
