"""
Authentic NASA MODIS MAIAC AOD (MCD19A2 Version 061) Acquisition Pipeline.

Source: NASA Earthdata / LP DAAC (data.lpdaac.earthdatacloud.nasa.gov).
Product: MCD19A2 Version 061 (Terra & Aqua Combined MAIAC Land AOD 1km).
Target Tile: h24v06 (Sinusoidal tile covering Delhi NCT and Indo-Gangetic Plains).
Authentication: NASA Earthdata Login via ~/.netrc

Required Variables in product:
  - Optical_Depth_055 (Aerosol Optical Depth at 0.55 µm)
  - Optical_Depth_047 (Aerosol Optical Depth at 0.47 µm)
  - AOD_QA (Quality Assurance bitmask flags)
"""

import os
import sys
import netrc
import hashlib
import time
import json
import urllib.request
import urllib.parse
from pathlib import Path
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import AUTHENTIC_MODIS_DIR, SPATIAL, ProvenanceStatus

def get_earthdata_session():
    """Initializes authenticated requests session using ~/.netrc."""
    secrets = netrc.netrc()
    auth_data = secrets.authenticators("urs.earthdata.nasa.gov")
    if not auth_data:
        raise RuntimeError("No credentials for urs.earthdata.nasa.gov found in ~/.netrc!")
    login, _, pwd = auth_data
    session = requests.Session()
    session.auth = (login, pwd)
    return session

def query_modis_cmr(start_date: str, end_date: str, tile: str = "h24v06"):
    """Queries NASA CMR for MCD19A2 granules covering Delhi."""
    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    params = {
        "short_name": "MCD19A2",
        "version": "061",
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "bounding_box": f"{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MAX_LAT}",
        "page_size": 2000
    }
    full_url = cmr_url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full_url, headers={"User-Agent": "UrbanAirQualityPatternClassifier/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    
    entries = data.get("feed", {}).get("entry", [])
    granules = []
    for e in entries:
        title = e.get("title", "")
        if tile in title:
            # Find data download link
            download_url = None
            for link in e.get("links", []):
                href = link.get("href", "")
                if href.endswith(".hdf") and ("lpdaac" in href or "nasa.gov" in href):
                    download_url = href
                    break
            if download_url:
                granules.append({
                    "title": title,
                    "download_url": download_url,
                    "time_start": e.get("time_start", ""),
                    "size_mb": float(e.get("granule_size", 0.0))
                })
    return granules

def download_modis_granule(granule_info: dict, session: requests.Session, output_dir: Path):
    """Downloads and verifies an authentic MODIS HDF granule."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{granule_info['title']}.hdf"
    target_path = output_dir / filename

    if target_path.exists() and target_path.stat().st_size > 1000000:
        # Verify HDF magic bytes
        with open(target_path, "rb") as f:
            magic = f.read(4)
        if magic == b"\x0e\x03\x13\x01":
            return target_path, "ALREADY_EXISTS"

    url = granule_info["download_url"]
    resp = session.get(url, stream=True, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP error {resp.status_code} downloading {filename}")

    tmp_path = output_dir / f"_tmp_{filename}"
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1048576):
            if chunk:
                f.write(chunk)

    # Verify HDF magic header
    with open(tmp_path, "rb") as f:
        magic = f.read(4)
    if magic != b"\x0e\x03\x13\x01":
        tmp_path.unlink()
        raise ValueError(f"Downloaded file {filename} does not contain valid HDF4 magic bytes: {magic}")

    if target_path.exists():
        target_path.unlink()
    tmp_path.rename(target_path)
    return target_path, "DOWNLOADED"

def acquire_modis_panel(granules: list):
    """Downloads a list of MODIS granules and records metadata and checksums."""
    session = get_earthdata_session()
    records = []
    print(f"Acquiring {len(granules)} authentic NASA MODIS MCD19A2 granules...")
    for idx, g in enumerate(granules):
        t0 = time.time()
        try:
            fpath, status = download_modis_granule(g, session, AUTHENTIC_MODIS_DIR)
            sz = fpath.stat().st_size
            with open(fpath, "rb") as fp:
                sha256 = hashlib.sha256(fp.read()).hexdigest()
            records.append({
                "granule_id": g["title"],
                "file_path": str(fpath.relative_to(AUTHENTIC_MODIS_DIR.parent.parent.parent)),
                "size_bytes": sz,
                "sha256": sha256,
                "status": status,
                "provenance": ProvenanceStatus.VERIFIED_AUTHENTIC
            })
            dt = time.time() - t0
            print(f"  [{idx+1}/{len(granules)}] {g['title']}: {status} ({sz / 1024 / 1024:.2f} MB in {dt:.1f}s)")
        except Exception as ex:
            print(f"  Error on {g['title']}: {ex}")
    return records

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Acquire authentic NASA MODIS MCD19A2 granules.")
    parser.add_argument("--mode", choices=["benchmark", "full_season", "annual"], default="benchmark",
                        help="benchmark (20 granules: 5/season), full_season (60 granules: 15/season), annual (365)")
    args = parser.parse_args()

    if args.mode == "benchmark":
        seasons = [
            ("2023-01-01", "2023-01-05"),  # Winter (5 days)
            ("2023-04-20", "2023-04-24"),  # Pre-Monsoon / Summer (5 days)
            ("2023-07-15", "2023-07-19"),  # Monsoon (5 days)
            ("2023-11-01", "2023-11-05"),  # Post-Monsoon (5 days)
        ]
    elif args.mode == "full_season":
        seasons = [
            ("2023-01-01", "2023-01-15"),  # Winter (15 days)
            ("2023-04-20", "2023-05-04"),  # Pre-Monsoon / Summer (15 days)
            ("2023-07-15", "2023-07-29"),  # Monsoon (15 days)
            ("2023-11-01", "2023-11-15"),  # Post-Monsoon (15 days)
        ]
    else:
        seasons = [("2023-01-01", "2023-12-31")]

    all_granules = []
    for s_start, s_end in seasons:
        grans = query_modis_cmr(s_start, s_end, tile="h24v06")
        all_granules.extend(grans)

    print(f"Mode [{args.mode}]: Discovered {len(all_granules)} authentic MODIS granules covering Delhi across 4 seasons.")
    acquire_modis_panel(all_granules)
