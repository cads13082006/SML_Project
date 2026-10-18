"""
Corrected Feature Engineering Pipeline for Delhi STAML Modeling.
Milestone: Checkpoint 3-G (CP3-G)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Implements 5 core scientific corrections:
1. Meteorological Wind-From Direction:
   theta_from = degrees(atan2(-U10, -V10)) % 360
   Calm wind (< 0.1 m/s) strictly produces NaN (not arbitrary 0 degrees).
2. Atmospheric Ventilation Index:
   VI = PBLH * wind_speed [m^2/s]
3. Angstrom Exponent Proxy:
   alpha_470_550 = -ln(AOD470 / AOD550) / ln(470 / 550)
   Strictly NaN if either AOD is non-positive or invalid. No epsilon substitution.
4. Projected Metric Spatiotemporal Encodings:
   Sinusoidal distance to Delhi centroid (Xc=7525453.45m, Yc=3185015.23m).
   Cyclical Day-of-Year, Month, Day-of-Week; Binary weekend flag; Categorical season.
5. Explicit QA-Derived Missingness Indicators:
   Binary flags distinguishing clear observation, cloud-screening, swath gaps, and orbital misses.
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3G_FeaturePipeline")

# Official Delhi NCT polygon centroid in MODIS Sinusoidal Tile h24v06 (Meters)
# Verified from delhi_nct_boundary.geojson
DELHI_CENTROID_SINU_X_M = 7525453.45
DELHI_CENTROID_SINU_Y_M = 3185015.23

# Natural log of wavelength ratio ln(470 / 550)
LN_WAVELENGTH_RATIO = float(np.log(470.0 / 550.0))  # approx -0.1570044

# Canonical Allowlist of 46 Predictor Features in Exact Sequence
CANONICAL_FEATURE_COLUMNS = [
    # 1. Spatial & Geometry (6 features)
    "sinu_x_m",
    "sinu_y_m",
    "centroid_lat",
    "centroid_lon",
    "dist_to_delhi_centroid_km",
    "nct_overlap_fraction",

    # 2. Temporal & Calendar (10 features)
    "sin_doy",
    "cos_doy",
    "sin_month",
    "cos_month",
    "sin_dow",
    "cos_dow",
    "is_weekend",
    "season_Winter",
    "season_Pre_Monsoon",
    "season_Monsoon",

    # 3. Atmospheric Meteorology - MERRA-2 (15 features)
    "merra2_pblh_overpass",
    "merra2_t2m_overpass",
    "merra2_u10m_overpass",
    "merra2_v10m_overpass",
    "merra2_wind_speed_overpass",
    "merra2_wind_direction_from_deg",
    "merra2_wind_dir_sin",
    "merra2_wind_dir_cos",
    "merra2_ventilation_index",
    "merra2_rh_overpass",
    "merra2_qv2m_overpass",
    "merra2_ps_overpass",
    "merra2_pblh_daily_mean",
    "merra2_t2m_daily_mean",
    "merra2_wind_speed_daily_mean",

    # 4. Satellite Aerosols - MODIS MAIAC (5 features)
    "modis_mean_aod_047",
    "modis_mean_aod_055",
    "modis_angstrom_exponent_470_550",
    "modis_valid_coverage_fraction",
    "modis_valid_passes_count",

    # 5. Satellite Trace Gas - Sentinel-5P TROPOMI (4 features)
    "s5p_area_weighted_no2_mol_m2",
    "s5p_valid_coverage_fraction",
    "s5p_contributing_footprints_count",
    "s5p_mean_qa",

    # 6. Sensor Missingness & QA Indicators (6 features)
    "is_observed_modis",
    "modis_missing_cloud_screened",
    "modis_missing_no_swath",
    "is_observed_s5p",
    "s5p_missing_cloud_screened",
    "s5p_missing_orbital_gap"
]


def compute_meteorological_wind_features(u10: np.ndarray, v10: np.ndarray, min_speed: float = 0.1):
    """
    Computes meteorological wind-from direction:
    theta_from = degrees(atan2(-U10, -V10)) % 360
    Calm wind (< min_speed m/s) produces NaN direction (not arbitrary 0 degrees).
    """
    u = np.asarray(u10, dtype=float)
    v = np.asarray(v10, dtype=float)
    speed = np.sqrt(u**2 + v**2)

    # Meteorological direction calculation
    rad_from = np.arctan2(-u, -v)
    deg_from = np.degrees(rad_from) % 360.0

    # Calm wind mask: direction is physically undefined
    calm_mask = (speed < min_speed) | np.isnan(u) | np.isnan(v)
    deg_from[calm_mask] = np.nan

    # Cyclical sin and cos
    rad_valid = np.radians(deg_from)
    wind_sin = np.sin(rad_valid)
    wind_cos = np.cos(rad_valid)

    return deg_from, speed, wind_sin, wind_cos


def compute_ventilation_index(pblh: np.ndarray, wind_speed: np.ndarray):
    """
    Ventilation Index: VI = PBLH * wind_speed [m^2/s]
    Atmospheric dispersion proxy. Invalid or negative inputs produce NaN.
    """
    p = np.asarray(pblh, dtype=float)
    w = np.asarray(wind_speed, dtype=float)
    valid_mask = (p > 0) & (w >= 0) & np.isfinite(p) & np.isfinite(w)

    vi = np.full(len(p), np.nan, dtype=float)
    vi[valid_mask] = p[valid_mask] * w[valid_mask]
    return vi


def compute_angstrom_exponent(aod470: np.ndarray, aod550: np.ndarray):
    """
    Angstrom Exponent Proxy: alpha = -ln(AOD470 / AOD550) / ln(470 / 550)
    Both AOD values must be strictly positive and finite.
    Invalid, zero, or cloud-screened inputs produce NaN. Zero epsilon substitution.
    """
    a470 = np.asarray(aod470, dtype=float)
    a550 = np.asarray(aod550, dtype=float)
    valid_mask = (a470 > 0.0) & (a550 > 0.0) & np.isfinite(a470) & np.isfinite(a550)

    alpha = np.full(len(a470), np.nan, dtype=float)
    ratio = a470[valid_mask] / a550[valid_mask]
    alpha[valid_mask] = -np.log(ratio) / LN_WAVELENGTH_RATIO
    return alpha


def engineer_master_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the full CP3-G feature engineering pipeline to an input DataFrame.
    Returns a DataFrame containing the exact 46 canonical predictor features.
    """
    df = df_input.copy()
    n_rows = len(df)

    # 1. Spatial Features
    # Distance to Delhi NCT Centroid in kilometers
    dx = df["sinu_x_m"].values - DELHI_CENTROID_SINU_X_M
    dy = df["sinu_y_m"].values - DELHI_CENTROID_SINU_Y_M
    df["dist_to_delhi_centroid_km"] = np.sqrt(dx**2 + dy**2) / 1000.0

    # 2. Temporal Cyclical Features
    if "day_of_year" not in df.columns:
        dt = pd.to_datetime(df["date"])
        df["day_of_year"] = dt.dt.dayofyear
        df["month"] = dt.dt.month
        df["day_of_week"] = dt.dt.dayofweek

    doy = df["day_of_year"].values
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    month = df["month"].values if "month" in df.columns else pd.to_datetime(df["date"]).dt.month.values
    df["sin_month"] = np.sin(2.0 * np.pi * month / 12.0)
    df["cos_month"] = np.cos(2.0 * np.pi * month / 12.0)

    dow = df["day_of_week"].values if "day_of_week" in df.columns else pd.to_datetime(df["date"]).dt.dayofweek.values
    df["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Weekend flag (1 for Sat/Sun, 0 for Mon-Fri)
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (dow >= 5).astype(np.int8)
    else:
        df["is_weekend"] = df["is_weekend"].astype(np.int8)

    # Seasonal one-hot encoding (Post-Monsoon as reference category to avoid collinearity)
    season_series = df["season"] if "season" in df.columns else pd.Series("Winter", index=df.index)
    df["season_Winter"] = (season_series == "Winter").astype(np.int8)
    df["season_Pre_Monsoon"] = (season_series == "Pre-Monsoon").astype(np.int8)
    df["season_Monsoon"] = (season_series == "Monsoon").astype(np.int8)

    # 3. Atmospheric Wind Features & Ventilation Index
    u10 = df["merra2_u10m_overpass"].values
    v10 = df["merra2_v10m_overpass"].values
    deg_from, spd, s_dir, c_dir = compute_meteorological_wind_features(u10, v10, min_speed=0.1)

    df["merra2_wind_speed_overpass"] = spd
    df["merra2_wind_direction_from_deg"] = deg_from
    df["merra2_wind_dir_sin"] = s_dir
    df["merra2_wind_dir_cos"] = c_dir

    pblh = df["merra2_pblh_overpass"].values
    df["merra2_ventilation_index"] = compute_ventilation_index(pblh, spd)

    # 4. Satellite Aerosol Features & Angstrom Exponent
    aod470 = df["modis_mean_aod_047"].values
    aod550 = df["modis_mean_aod_055"].values
    df["modis_angstrom_exponent_470_550"] = compute_angstrom_exponent(aod470, aod550)

    # 5. Explicit Missingness Indicators from Source Provenance
    # MODIS missingness
    modis_reason = df["modis_missingness_reason"].fillna("NO_SWATH_OR_FILL")
    df["is_observed_modis"] = (modis_reason == "OBSERVED").astype(np.int8)
    df["modis_missing_cloud_screened"] = (modis_reason == "CLOUD_SCREENED").astype(np.int8)
    df["modis_missing_no_swath"] = (modis_reason.isin(["NO_SWATH_OR_FILL", "OUTSIDE_GRID"])).astype(np.int8)

    # Sentinel-5P missingness
    s5p_reason = df["s5p_missingness_reason"].fillna("DOMAIN_ORBITAL_GAP")
    df["is_observed_s5p"] = (s5p_reason == "OBSERVED").astype(np.int8)
    df["s5p_missing_cloud_screened"] = (s5p_reason == "CLOUD_SCREENED").astype(np.int8)
    df["s5p_missing_orbital_gap"] = (s5p_reason.isin(["PARTIAL_SWATH_EDGE_MISS", "DOMAIN_ORBITAL_GAP"])).astype(np.int8)

    # Cast canonical columns strictly to float32 or int8
    for col in CANONICAL_FEATURE_COLUMNS:
        if col.startswith("is_") or col.startswith("season_") or "missing_" in col or col == "modis_valid_passes_count":
            df[col] = df[col].astype(np.int8)
        else:
            df[col] = df[col].astype(np.float32)

    return df[CANONICAL_FEATURE_COLUMNS]
