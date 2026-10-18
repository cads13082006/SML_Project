"""
Authentic NASA MERRA-2 Atmospheric Reanalysis Acquisition Pipeline.

Source: NASA Global Modeling and Assimilation Office (GMAO) / GES DISC.
Products:
  - M2T1NXFLX (v5.12.4): 2D Surface Flux Diagnostics (PBLH)
  - M2T1NXSLV (v5.12.4): 2D Single-Level Diagnostics (T2M, U10M, V10M, QV2M, PS)
Mechanism: Earthdata Cloud OPeNDAP Server (opendap.earthdata.nasa.gov)
Authentication: NASA Earthdata Login via ~/.netrc

Authentic variables acquired for Delhi NCT bounding domain:
  - PBLH (m): Planetary boundary layer height
  - T2M (K): 2-meter air temperature
  - U10M (m s-1): 10-meter eastward wind component
  - V10M (m s-1): 10-meter northward wind component
  - PS (Pa): Surface pressure
  - QV2M (kg kg-1): 2-meter specific humidity
  - RH (%): Scientifically derived surface relative humidity (Bolton/Tetens formula)
"""

import os
import sys
import netrc
import hashlib
import time
from pathlib import Path
from datetime import datetime, timedelta
import requests
import xarray as xr
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import AUTHENTIC_MERRA2_DIR, SPATIAL, ProvenanceStatus

def compute_rh(t2m_k, qv2m_kgkg, ps_pa):
    """
    Scientifically derives Relative Humidity (%) from 2m Temperature (K),
    Specific Humidity (kg/kg), and Surface Pressure (Pa) using Bolton (1980).
    """
    # Vapor pressure e (Pa)
    e = (qv2m_kgkg * ps_pa) / (0.622 + 0.378 * qv2m_kgkg)
    # Saturation vapor pressure es (Pa) over liquid water
    temp_c = t2m_k - 273.15
    es = 611.2 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    rh = 100.0 * (e / es)
    return np.clip(rh, 0.0, 100.0)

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

def acquire_merra2_date(date_str: str, session: requests.Session, output_dir: Path):
    """
    Acquires authentic MERRA-2 FLX and SLV spatial subsets for Delhi on a given date (YYYYMMDD).
    Delhi grid indices: lat [236:238], lon [410:412].
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target_nc = output_dir / f"MERRA2_delhi_authentic_{date_str}.nc"
    if target_nc.exists() and target_nc.stat().st_size > 1000:
        return target_nc, "ALREADY_EXISTS"

    flx_url = (
        f"https://opendap.earthdata.nasa.gov/collections/C1276812838-GES_DISC/granules/"
        f"M2T1NXFLX.5.12.4%3AMERRA2_400.tavg1_2d_flx_Nx.{date_str}.nc4.nc?"
        f"PBLH[0:23][236:238][410:412],lat[236:238],lon[410:412],time[0:23]"
    )
    slv_url = (
        f"https://opendap.earthdata.nasa.gov/collections/C1276812863-GES_DISC/granules/"
        f"M2T1NXSLV.5.12.4%3AMERRA2_400.tavg1_2d_slv_Nx.{date_str}.nc4.nc?"
        f"T2M[0:23][236:238][410:412],U10M[0:23][236:238][410:412],V10M[0:23][236:238][410:412],"
        f"QV2M[0:23][236:238][410:412],PS[0:23][236:238][410:412],lat[236:238],lon[410:412],time[0:23]"
    )

    r_flx = session.get(flx_url, timeout=30)
    if r_flx.status_code != 200:
        raise RuntimeError(f"Failed to fetch MERRA-2 FLX for {date_str}: HTTP {r_flx.status_code}")

    r_slv = session.get(slv_url, timeout=30)
    if r_slv.status_code != 200:
        raise RuntimeError(f"Failed to fetch MERRA-2 SLV for {date_str}: HTTP {r_slv.status_code}")

    tmp_flx = output_dir / f"_tmp_flx_{date_str}.nc"
    tmp_slv = output_dir / f"_tmp_slv_{date_str}.nc"
    with open(tmp_flx, "wb") as f:
        f.write(r_flx.content)
    with open(tmp_slv, "wb") as f:
        f.write(r_slv.content)

    ds_flx = xr.open_dataset(tmp_flx)
    ds_slv = xr.open_dataset(tmp_slv)

    # Compute derived Relative Humidity
    rh_arr = compute_rh(ds_slv["T2M"].values, ds_slv["QV2M"].values, ds_slv["PS"].values)

    # Merge into a single daily authentic NetCDF
    merged = xr.Dataset(
        data_vars={
            "PBLH": (["time", "lat", "lon"], ds_flx["PBLH"].values, {
                "long_name": "Planetary boundary layer height",
                "units": "m",
                "source": "NASA GMAO MERRA-2 M2T1NXFLX v5.12.4"
            }),
            "T2M": (["time", "lat", "lon"], ds_slv["T2M"].values, {
                "long_name": "2-meter air temperature",
                "units": "K",
                "source": "NASA GMAO MERRA-2 M2T1NXSLV v5.12.4"
            }),
            "U10M": (["time", "lat", "lon"], ds_slv["U10M"].values, {
                "long_name": "10-meter eastward wind component",
                "units": "m s-1",
                "source": "NASA GMAO MERRA-2 M2T1NXSLV v5.12.4"
            }),
            "V10M": (["time", "lat", "lon"], ds_slv["V10M"].values, {
                "long_name": "10-meter northward wind component",
                "units": "m s-1",
                "source": "NASA GMAO MERRA-2 M2T1NXSLV v5.12.4"
            }),
            "QV2M": (["time", "lat", "lon"], ds_slv["QV2M"].values, {
                "long_name": "2-meter specific humidity",
                "units": "kg kg-1",
                "source": "NASA GMAO MERRA-2 M2T1NXSLV v5.12.4"
            }),
            "PS": (["time", "lat", "lon"], ds_slv["PS"].values, {
                "long_name": "Surface pressure",
                "units": "Pa",
                "source": "NASA GMAO MERRA-2 M2T1NXSLV v5.12.4"
            }),
            "RH": (["time", "lat", "lon"], rh_arr.astype(np.float32), {
                "long_name": "Surface relative humidity (derived)",
                "units": "%",
                "method": "Derived from authentic T2M, QV2M, and PS using Bolton (1980) formula"
            }),
        },
        coords={
            "time": ds_flx["time"].values,
            "lat": ds_flx["lat"].values,
            "lon": ds_flx["lon"].values,
        },
        attrs={
            "title": f"Authentic NASA GMAO MERRA-2 Reanalysis Subset over Delhi NCT ({date_str})",
            "institution": "NASA Global Modeling and Assimilation Office (GMAO) / GES DISC",
            "collection": "M2T1NXFLX & M2T1NXSLV Version 5.12.4",
            "provenance_status": ProvenanceStatus.VERIFIED_AUTHENTIC,
            "observation_date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}",
            "spatial_extent": "Delhi NCT (Lat 28.0-29.0N, Lon 76.25-77.50E)",
            "Conventions": "CF-1.7",
        }
    )

    merged.to_netcdf(target_nc, engine="netcdf4", format="NETCDF4")
    ds_flx.close()
    ds_slv.close()
    tmp_flx.unlink(missing_ok=True)
    tmp_slv.unlink(missing_ok=True)
    return target_nc, "DOWNLOADED"

def acquire_merra2_seasonal_panel(dates: list):
    """Acquires authentic MERRA-2 files for a given list of YYYYMMDD date strings."""
    session = get_earthdata_session()
    records = []
    print(f"Acquiring authentic NASA MERRA-2 data for {len(dates)} dates...")
    for idx, d_str in enumerate(dates):
        try:
            nc_path, status = acquire_merra2_date(d_str, session, AUTHENTIC_MERRA2_DIR)
            sz = nc_path.stat().st_size
            with open(nc_path, "rb") as f:
                sha256 = hashlib.sha256(f.read()).hexdigest()
            records.append({
                "date": f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:8]}",
                "granule_id": f"MERRA2_delhi_authentic_{d_str}.nc",
                "file_path": str(nc_path.relative_to(AUTHENTIC_MERRA2_DIR.parent.parent.parent)),
                "size_bytes": sz,
                "sha256": sha256,
                "status": status,
                "provenance": ProvenanceStatus.VERIFIED_AUTHENTIC
            })
            if (idx + 1) % 10 == 0 or idx == len(dates) - 1:
                print(f"  Progress: [{idx+1}/{len(dates)}] dates processed. Latest: {d_str} ({status})")
        except Exception as ex:
            print(f"  Error on {d_str}: {ex}")
    return records

if __name__ == "__main__":
    # 60 representative seasonal dates (15 days per season) across 2023
    winter = [f"202301{d:02d}" for d in range(1, 16)]
    summer = [f"202304{d:02d}" for d in range(20, 31)] + [f"202305{d:02d}" for d in range(1, 5)]
    monsoon = [f"202307{d:02d}" for d in range(15, 30)]
    post_monsoon = [f"202311{d:02d}" for d in range(1, 16)]
    seasonal_dates = winter + summer + monsoon + post_monsoon

    acquire_merra2_seasonal_panel(seasonal_dates)
