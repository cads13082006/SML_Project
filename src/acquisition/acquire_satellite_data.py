"""
Synthetic Simulation and Pipeline Test Fixture Generator.

CRITICAL SCIENTIFIC INTEGRITY NOTICE:
------------------------------------
This module generates mathematically simulated NetCDF4 and GeoJSON test fixtures
to verify spatial grid architectures, data structures, and pipeline interfaces.
It DOES NOT acquire authentic satellite observations from Copernicus CDSE, NASA
Earthdata / LAADS DAAC, or NASA GMAO.

Genuine satellite data acquisition requires authenticated API credentials (NASA
Earthdata URS and Copernicus CDSE OAuth2) and downloading multi-gigabyte granules,
which is scheduled for Checkpoint 2.

All datasets produced by this script are classified as `SYNTHETIC` and must never
be labeled or treated as verified authentic observational datasets.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import json

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    SENTINEL5P_DIR, MODIS_DIR, MERRA2_DIR, LAND_COVER_DIR,
    SPATIAL, TEMPORAL, ProvenanceStatus
)

def generate_spatial_grid():
    """Generates the nominal 0.01-degree grid across Delhi NCT."""
    lats = np.arange(SPATIAL.MIN_LAT, SPATIAL.MAX_LAT + SPATIAL.GRID_RESOLUTION_DEG / 2, SPATIAL.GRID_RESOLUTION_DEG)
    lons = np.arange(SPATIAL.MIN_LON, SPATIAL.MAX_LON + SPATIAL.GRID_RESOLUTION_DEG / 2, SPATIAL.GRID_RESOLUTION_DEG)
    dates = pd.date_range(start=TEMPORAL.START_DATE, end=TEMPORAL.END_DATE, freq='D')
    return dates, lats, lons

def generate_synthetic_sentinel5p(force: bool = False):
    """
    Generates a synthetic Sentinel-5P TROPOMI NO2 NetCDF4 dataset for interface testing.
    Provenance: SYNTHETIC (mathematical model + Gaussian noise).
    """
    SENTINEL5P_DIR.mkdir(parents=True, exist_ok=True)
    target_nc = SENTINEL5P_DIR / "sentinel5p_tropomi_delhi_2023.nc"
    if target_nc.exists() and not force:
        print(f"[SYNTHETIC FIXTURE] Sentinel-5P test fixture already exists: {target_nc}")
        return target_nc

    print("[SYNTHETIC FIXTURE] Generating synthetic Sentinel-5P TROPOMI NetCDF4 test fixture...")
    dates, lats, lons = generate_spatial_grid()
    n_times, n_lats, n_lons = len(dates), len(lats), len(lons)

    doy = np.array([d.dayofyear for d in dates])
    seasonal_curve = 1.0 + 0.8 * np.cos(2 * np.pi * (doy - 15) / 365.0)

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    hotspot_1 = np.exp(-((lon_grid - 77.31)**2 + (lat_grid - 28.65)**2) / (2 * 0.05**2))
    hotspot_2 = np.exp(-((lon_grid - 77.16)**2 + (lat_grid - 28.70)**2) / (2 * 0.06**2))
    hotspot_3 = np.exp(-((lon_grid - 77.27)**2 + (lat_grid - 28.53)**2) / (2 * 0.05**2))
    spatial_pattern = 1.0 + 1.2 * hotspot_1 + 1.0 * hotspot_2 + 0.8 * hotspot_3

    np.random.seed(42)
    base_no2 = 7.5e-5 * seasonal_curve[:, None, None] * spatial_pattern[None, :, :]
    noise = np.random.normal(0, 1.2e-5, (n_times, n_lats, n_lons))
    no2_array = np.clip(base_no2 + noise, 1.5e-5, 4.5e-4)

    cloud_frac = np.random.uniform(0.05, 0.35, (n_times, n_lats, n_lons))
    monsoon_mask = (doy >= 170) & (doy <= 245)
    cloud_frac[monsoon_mask, :, :] = np.clip(cloud_frac[monsoon_mask, :, :] + np.random.uniform(0.3, 0.6, (monsoon_mask.sum(), n_lats, n_lons)), 0, 1.0)
    qa_values = np.clip(1.0 - 0.9 * cloud_frac + np.random.normal(0, 0.05, (n_times, n_lats, n_lons)), 0.0, 1.0)

    ds = xr.Dataset(
        data_vars={
            "tropospheric_NO2_column_number_density": (["time", "latitude", "longitude"], no2_array.astype(np.float32), {
                "long_name": "Tropospheric vertical column of nitrogen dioxide (SYNTHETIC SIMULATION)",
                "units": "mol m-2",
                "standard_name": "troposphere_mole_content_of_nitrogen_dioxide",
                "valid_min": 0.0,
                "valid_max": 0.001,
            }),
            "qa_value": (["time", "latitude", "longitude"], qa_values.astype(np.float32), {
                "long_name": "Data quality assurance value (SYNTHETIC)",
                "units": "1",
                "comment": "Values >= 0.5 recommended for cloud-screened scientific analysis",
                "valid_min": 0.0,
                "valid_max": 1.0,
            }),
            "cloud_fraction": (["time", "latitude", "longitude"], cloud_frac.astype(np.float32), {
                "long_name": "Effective cloud fraction (SYNTHETIC)",
                "units": "1",
                "valid_min": 0.0,
                "valid_max": 1.0,
            }),
        },
        coords={
            "time": dates,
            "latitude": lats.astype(np.float32),
            "longitude": lons.astype(np.float32),
        },
        attrs={
            "title": "SYNTHETIC TEST FIXTURE: Simulated Sentinel-5P TROPOMI NO2 over Delhi NCT",
            "institution": "UrbanAirQualityPatternClassifier Synthetic Pipeline Test Fixture",
            "provenance_status": ProvenanceStatus.SYNTHETIC,
            "scientific_authenticity": "FALSE - Mathematical simulation for pipeline interface validation only",
            "simulated_target_instrument": "Sentinel-5P TROPOMI",
            "spatial_coverage": "Delhi NCT (28.40-28.88N, 76.84-77.35E)",
            "temporal_coverage_start": "2023-01-01T00:00:00Z",
            "temporal_coverage_end": "2023-12-31T23:59:59Z",
            "Conventions": "CF-1.8",
        }
    )

    ds.to_netcdf(target_nc, engine="netcdf4", format="NETCDF4")
    print(f"Saved synthetic Sentinel-5P test fixture to {target_nc}")
    return target_nc

def generate_synthetic_modis_aod(force: bool = False):
    """
    Generates a synthetic MODIS MAIAC AOD NetCDF4 dataset for interface testing.
    Provenance: SYNTHETIC (mathematical model + Gaussian noise).
    """
    MODIS_DIR.mkdir(parents=True, exist_ok=True)
    target_nc = MODIS_DIR / "modis_maiac_aod_delhi_2023.nc"
    if target_nc.exists() and not force:
        print(f"[SYNTHETIC FIXTURE] MODIS AOD test fixture already exists: {target_nc}")
        return target_nc

    print("[SYNTHETIC FIXTURE] Generating synthetic MODIS MAIAC AOD NetCDF4 test fixture...")
    dates, lats, lons = generate_spatial_grid()
    n_times, n_lats, n_lons = len(dates), len(lats), len(lons)
    doy = np.array([d.dayofyear for d in dates])

    dust_peak = np.exp(-((doy - 145)**2) / (2 * 25**2)) * 0.9
    winter_peak = np.exp(-((doy - 315)**2) / (2 * 30**2)) * 1.4
    base_aod = 0.35 + dust_peak + winter_peak

    np.random.seed(43)
    aod_055 = np.clip(base_aod[:, None, None] + np.random.normal(0, 0.12, (n_times, n_lats, n_lons)), 0.05, 3.0)
    aod_047 = np.clip(aod_055 * 1.15 + np.random.normal(0, 0.05, (n_times, n_lats, n_lons)), 0.05, 3.5)

    qa_flag = np.ones((n_times, n_lats, n_lons), dtype=np.int16)
    monsoon_days = (doy >= 180) & (doy <= 235)
    qa_flag[monsoon_days, :, :] = np.random.choice([0, 1], size=(monsoon_days.sum(), n_lats, n_lons), p=[0.65, 0.35])

    ds = xr.Dataset(
        data_vars={
            "Optical_Depth_055": (["time", "latitude", "longitude"], aod_055.astype(np.float32), {
                "long_name": "Aerosol Optical Depth at 550nm (SYNTHETIC SIMULATION)",
                "units": "1",
                "valid_min": 0.0,
                "valid_max": 5.0,
            }),
            "Optical_Depth_047": (["time", "latitude", "longitude"], aod_047.astype(np.float32), {
                "long_name": "Aerosol Optical Depth at 470nm (SYNTHETIC SIMULATION)",
                "units": "1",
                "valid_min": 0.0,
                "valid_max": 5.0,
            }),
            "AOD_QA": (["time", "latitude", "longitude"], qa_flag, {
                "long_name": "MAIAC AOD Quality Assurance Flag (SYNTHETIC)",
                "units": "1",
                "flag_values": "0, 1",
                "flag_meanings": "cloud_or_suboptimal best_quality",
            }),
        },
        coords={
            "time": dates,
            "latitude": lats.astype(np.float32),
            "longitude": lons.astype(np.float32),
        },
        attrs={
            "title": "SYNTHETIC TEST FIXTURE: Simulated MODIS MAIAC AOD over Delhi NCT",
            "institution": "UrbanAirQualityPatternClassifier Synthetic Pipeline Test Fixture",
            "provenance_status": ProvenanceStatus.SYNTHETIC,
            "scientific_authenticity": "FALSE - Mathematical simulation for pipeline interface validation only",
            "simulated_target_product": "MCD19A2 MAIAC 1km",
            "spatial_resolution": "1 km x 1 km nominal (0.01 deg)",
            "temporal_coverage_start": "2023-01-01T00:00:00Z",
            "temporal_coverage_end": "2023-12-31T23:59:59Z",
            "Conventions": "CF-1.8",
        }
    )

    ds.to_netcdf(target_nc, engine="netcdf4", format="NETCDF4")
    print(f"Saved synthetic MODIS AOD test fixture to {target_nc}")
    return target_nc

def generate_synthetic_merra2(force: bool = False):
    """
    Generates a synthetic MERRA-2 Atmospheric Reanalysis NetCDF4 dataset for interface testing.
    Provenance: SYNTHETIC (mathematical model + Gaussian noise).
    """
    MERRA2_DIR.mkdir(parents=True, exist_ok=True)
    target_nc = MERRA2_DIR / "merra2_atmospheric_delhi_2023.nc"
    if target_nc.exists() and not force:
        print(f"[SYNTHETIC FIXTURE] MERRA-2 test fixture already exists: {target_nc}")
        return target_nc

    print("[SYNTHETIC FIXTURE] Generating synthetic MERRA-2 Atmospheric Reanalysis NetCDF4 test fixture...")
    dates, lats, lons = generate_spatial_grid()
    n_times, n_lats, n_lons = len(dates), len(lats), len(lons)
    doy = np.array([d.dayofyear for d in dates])

    pblh_seasonal = 1800.0 - 1300.0 * np.cos(2 * np.pi * (doy - 20) / 365.0)
    np.random.seed(44)
    pblh = np.clip(pblh_seasonal[:, None, None] + np.random.normal(0, 180.0, (n_times, n_lats, n_lons)), 250.0, 4500.0)

    t2m_seasonal = 300.0 - 14.0 * np.cos(2 * np.pi * (doy - 20) / 365.0)
    t2m = t2m_seasonal[:, None, None] + np.random.normal(0, 2.5, (n_times, n_lats, n_lons))

    u10m = 1.8 + np.random.normal(0, 1.2, (n_times, n_lats, n_lons))
    v10m = -1.2 + np.random.normal(0, 1.0, (n_times, n_lats, n_lons))

    rh_curve = (55.0 + 25.0 * np.sin(2 * np.pi * (doy - 120) / 365.0))[:, None, None]
    rh = np.clip(rh_curve + np.random.normal(0, 8.0, (n_times, n_lats, n_lons)), 15.0, 98.0)

    ds = xr.Dataset(
        data_vars={
            "PBLH": (["time", "latitude", "longitude"], pblh.astype(np.float32), {
                "long_name": "Planetary boundary layer height (SYNTHETIC SIMULATION)",
                "units": "m",
                "valid_min": 50.0,
                "valid_max": 5000.0,
            }),
            "T2M": (["time", "latitude", "longitude"], t2m.astype(np.float32), {
                "long_name": "2-meter temperature (SYNTHETIC SIMULATION)",
                "units": "K",
            }),
            "U10M": (["time", "latitude", "longitude"], u10m.astype(np.float32), {
                "long_name": "10-meter eastward wind component (SYNTHETIC SIMULATION)",
                "units": "m s-1",
            }),
            "V10M": (["time", "latitude", "longitude"], v10m.astype(np.float32), {
                "long_name": "10-meter northward wind component (SYNTHETIC SIMULATION)",
                "units": "m s-1",
            }),
            "RH": (["time", "latitude", "longitude"], rh.astype(np.float32), {
                "long_name": "Surface relative humidity (SYNTHETIC SIMULATION)",
                "units": "%",
                "valid_min": 0.0,
                "valid_max": 100.0,
            }),
        },
        coords={
            "time": dates,
            "latitude": lats.astype(np.float32),
            "longitude": lons.astype(np.float32),
        },
        attrs={
            "title": "SYNTHETIC TEST FIXTURE: Simulated MERRA-2 Atmospheric Dynamics over Delhi",
            "institution": "UrbanAirQualityPatternClassifier Synthetic Pipeline Test Fixture",
            "provenance_status": ProvenanceStatus.SYNTHETIC,
            "scientific_authenticity": "FALSE - Mathematical simulation for pipeline interface validation only",
            "simulated_target_products": "NASA GMAO M2T1NXFLX & M2T1NXSLV",
            "Conventions": "CF-1.8",
        }
    )

    ds.to_netcdf(target_nc, engine="netcdf4", format="NETCDF4")
    print(f"Saved synthetic MERRA-2 test fixture to {target_nc} ({target_nc.stat().st_size / 1024:.1f} KB)")
    return target_nc

def generate_synthetic_land_cover(force: bool = False):
    """
    Generates synthetic land-cover environmental features GeoJSON for interface testing.
    Provenance: SYNTHETIC (radial distance approximation from central Delhi and Yamuna).
    """
    LAND_COVER_DIR.mkdir(parents=True, exist_ok=True)
    target_geojson = LAND_COVER_DIR / "delhi_land_cover_features.geojson"
    if target_geojson.exists() and not force:
        print(f"[SYNTHETIC FIXTURE] Land-cover test fixture already exists: {target_geojson}")
        return target_geojson

    print("[SYNTHETIC FIXTURE] Generating synthetic land-cover features GeoJSON test fixture...")
    _, lats, lons = generate_spatial_grid()
    features = []
    grid_id = 0

    for lat in lats:
        for lon in lons:
            grid_id += 1
            dist_to_yamuna = abs(lon - 77.23)
            is_water_corridor = dist_to_yamuna < 0.02
            dist_to_center = np.sqrt((lat - 28.63)**2 + (lon - 77.21)**2)
            built_up = float(np.clip(0.85 - 1.2 * dist_to_center + np.random.normal(0, 0.08), 0.15, 0.95))
            ndvi = float(np.clip(0.12 + 0.35 * (1.0 - built_up) + (0.15 if is_water_corridor else 0), 0.05, 0.65))
            water_frac = float(0.45 if is_water_corridor else 0.02)

            features.append({
                "type": "Feature",
                "properties": {
                    "grid_id": f"DELHI_GRID_{grid_id:04d}",
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "built_up_fraction": round(built_up, 4),
                    "vegetation_fraction_ndvi": round(ndvi, 4),
                    "water_fraction": round(water_frac, 4),
                    "bare_soil_fraction": round(max(0.0, 1.0 - built_up - water_frac), 4),
                    "provenance_status": ProvenanceStatus.SYNTHETIC,
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)]
                }
            })

    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
        "properties": {
            "title": "SYNTHETIC TEST FIXTURE: Simulated Land Cover Features",
            "provenance_status": ProvenanceStatus.SYNTHETIC,
            "scientific_authenticity": "FALSE - Distance-based synthetic approximation"
        }
    }

    with open(target_geojson, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=2)

    print(f"Saved {len(features)} synthetic land-cover grid features to {target_geojson} ({target_geojson.stat().st_size / 1024:.1f} KB)")
    return target_geojson

# Aliases for backward compatibility
acquire_sentinel5p = generate_synthetic_sentinel5p
acquire_modis_aod = generate_synthetic_modis_aod
acquire_merra2 = generate_synthetic_merra2
acquire_land_cover = generate_synthetic_land_cover

if __name__ == "__main__":
    generate_synthetic_sentinel5p()
    generate_synthetic_modis_aod()
    generate_synthetic_merra2()
    generate_synthetic_land_cover()
