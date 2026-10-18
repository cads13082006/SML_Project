"""
Authentic Sentinel-5P TROPOMI NO2 Acquisition Pipeline.

Source: Copernicus Sentinel-5P / ESA, mirrored by NASA GES DISC.
Product: S5P_L2__NO2____HiR Version 2 (OFFL / RPRO L2 Tropospheric NO2 Column).
Sensor: TROPOMI (TROPOspheric Monitoring Instrument) on Sentinel-5 Precursor.
Authentication: NASA Earthdata Login via ~/.netrc

Required Variables:
  - nitrogendioxide_tropospheric_column (mol m-2)
  - qa_value (dimensionless, 0.0 - 1.0; recommended qa_value > 0.50 for cloud screening)
  - cloud_fraction_crb / apparent_scene_albedo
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
from config import AUTHENTIC_SENTINEL5P_DIR, SPATIAL, ProvenanceStatus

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

def query_sentinel5p_cmr(start_date: str, end_date: str):
    """Queries NASA CMR for Sentinel-5P TROPOMI NO2 granules covering Delhi."""
    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    params = {
        "short_name": "S5P_L2__NO2____HiR",
        "version": "2",
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "bounding_box": f"{SPATIAL.MIN_LON},{SPATIAL.MIN_LAT},{SPATIAL.MAX_LON},{SPATIAL.MAX_LAT}",
        "page_size": 100
    }
    full_url = cmr_url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full_url, headers={"User-Agent": "UrbanAirQualityPatternClassifier/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    entries = data.get("feed", {}).get("entry", [])
    granules = []
    for e in entries:
        title = e.get("title", "")
        # Find https data download link from gesdisc
        download_url = None
        for link in e.get("links", []):
            href = link.get("href", "")
            if href.endswith(".nc") and "gesdisc" in href:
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

def download_sentinel5p_granule(granule_info: dict, session: requests.Session, output_dir: Path):
    """Downloads and verifies an authentic Sentinel-5P Level 2 NetCDF granule."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # The title may have prefix like "S5P_L2__NO2____HiR.2:S5P_OFFL_..."
    raw_title = granule_info["title"]
    filename = raw_title.split(":")[-1] if ":" in raw_title else raw_title
    if not filename.endswith(".nc"):
        filename += ".nc"
    target_path = output_dir / filename

    if target_path.exists() and target_path.stat().st_size > 50000000:
        # Verify NetCDF4 / HDF5 magic bytes
        with open(target_path, "rb") as f:
            magic = f.read(4)
        if magic == b"\x89HDF":
            return target_path, "ALREADY_EXISTS"

    url = granule_info["download_url"]
    resp = session.get(url, stream=True, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP error {resp.status_code} downloading {filename}")

    tmp_path = output_dir / f"_tmp_{filename}"
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=2097152): # 2 MB chunks
            if chunk:
                f.write(chunk)

    # Verify HDF5 / NetCDF4 magic header
    with open(tmp_path, "rb") as f:
        magic = f.read(4)
    if magic != b"\x89HDF":
        tmp_path.unlink()
        raise ValueError(f"Downloaded file {filename} does not contain valid HDF5 magic bytes: {magic}")

    if target_path.exists():
        target_path.unlink()
    tmp_path.rename(target_path)
    return target_path, "DOWNLOADED"

def acquire_sentinel5p_seasonal_panel(selected_dates: list):
    """Acquires authentic Sentinel-5P granules covering the given dates."""
    session = get_earthdata_session()
    records = []
    print(f"Querying and acquiring authentic Sentinel-5P TROPOMI granules for {len(selected_dates)} seasonal dates...")
    for dt_str in selected_dates:
        try:
            grans = query_sentinel5p_cmr(dt_str, dt_str)
            if not grans:
                print(f"  No Sentinel-5P overpass found for {dt_str}")
                continue
            # Pick primary afternoon overpass
            g = grans[0]
            t0 = time.time()
            fpath, status = download_sentinel5p_granule(g, session, AUTHENTIC_SENTINEL5P_DIR)
            sz = fpath.stat().st_size
            with open(fpath, "rb") as fp:
                sha256 = hashlib.sha256(fp.read()).hexdigest()
            records.append({
                "date": dt_str,
                "granule_id": fpath.name,
                "file_path": str(fpath.relative_to(AUTHENTIC_SENTINEL5P_DIR.parent.parent.parent)),
                "size_bytes": sz,
                "sha256": sha256,
                "status": status,
                "provenance": ProvenanceStatus.VERIFIED_AUTHENTIC
            })
            dt = time.time() - t0
            print(f"  [{dt_str}] {fpath.name}: {status} ({sz / 1024 / 1024:.2f} MB in {dt:.1f}s)")
        except Exception as ex:
            print(f"  Error on {dt_str}: {ex}")
    return records

if __name__ == "__main__":
    # Representative seasonal anchor dates across all 4 seasons in 2023
    test_dates = [
        "2023-01-01",  # Winter
        "2023-04-25",  # Pre-Monsoon / Summer
        "2023-07-20",  # Monsoon
        "2023-11-05",  # Post-Monsoon
    ]
    acquire_sentinel5p_seasonal_panel(test_dates)
