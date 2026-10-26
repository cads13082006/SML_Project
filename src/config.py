"""
Central configuration module for Urban Air Quality Pattern Classifier (Delhi).
Defines paths, spatial/temporal bounds, grid definitions, and data source metadata.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Base Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_PILOT_DIR = PROCESSED_DATA_DIR / "cp2_pilot"
MANIFESTS_DIR = DATA_DIR / "manifests"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"

# Subdirectories for raw data sources (Authentic vs Synthetic Fixtures)
AUTHENTIC_SENTINEL5P_DIR = RAW_DATA_DIR / "sentinel5p" / "authentic"
AUTHENTIC_MODIS_DIR = RAW_DATA_DIR / "modis_aod" / "authentic"
AUTHENTIC_MERRA2_DIR = RAW_DATA_DIR / "merra2" / "authentic"
SYNTHETIC_FIXTURES_DIR = RAW_DATA_DIR / "synthetic_fixtures"

SENTINEL5P_DIR = RAW_DATA_DIR / "sentinel5p"
MODIS_DIR = RAW_DATA_DIR / "modis_aod"
LAND_COVER_DIR = RAW_DATA_DIR / "land_cover"
MERRA2_DIR = RAW_DATA_DIR / "merra2"
GROUND_OBS_DIR = RAW_DATA_DIR / "ground_observations"
DELHI_BOUNDARY_DIR = RAW_DATA_DIR / "delhi_boundary"


@dataclass(frozen=True)
class SpatialConfig:
    """Spatial bounding box and coordinate reference systems for Delhi."""
    # Delhi NCT Bounding Box (WGS84 Degrees)
    MIN_LAT: float = 28.40
    MAX_LAT: float = 28.88
    MIN_LON: float = 76.84
    MAX_LON: float = 77.35

    # Coordinate Reference Systems
    CRS_GEOGRAPHIC: str = "EPSG:4326"  # WGS84
    CRS_PROJECTED: str = "EPSG:32643"   # UTM Zone 43N (Metric)

    # Grid Cell Resolution (Nominal metric resolution in meters)
    GRID_RESOLUTION_METERS: int = 1000  # 1 km x 1 km nominal
    GRID_RESOLUTION_DEG: float = 0.01   # ~1.108 km (lat) x ~0.977 km (lon) at Delhi latitude (28.6°N)
    # Note on spatial aspect ratio: A regular 0.01° geographic grid is slightly non-square (1.108 km x 0.977 km).
    # Metric re-projection to EPSG:32643 (UTM Zone 43N) should be used whenever exact 1000m metric squares are required.

    @property
    def bbox_tuple(self) -> Tuple[float, float, float, float]:
        """Returns (min_lon, min_lat, max_lon, max_lat)."""
        return (self.MIN_LON, self.MIN_LAT, self.MAX_LON, self.MAX_LAT)


@dataclass(frozen=True)
class TemporalConfig:
    """Temporal window covering 1 full annual cycle (all 4 Delhi seasons)."""
    START_DATE: str = "2023-01-01"
    END_DATE: str = "2023-12-31"

    # Standard Indian Meteorological Department (IMD) seasonal classification for Delhi
    # Month-to-season mapping ensures unambiguous assignment within a calendar year
    MONTH_TO_SEASON: Dict[int, str] = field(default_factory=lambda: {
        1: "Winter",
        2: "Winter",
        3: "Pre-Monsoon",
        4: "Pre-Monsoon",
        5: "Pre-Monsoon",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon",
        12: "Winter",
    })

    # Exact calendar year 2023 date intervals for each season
    # Winter is split into two disjoint intervals within 2023 to avoid year-boundary rollover bugs
    SEASONS_2023: Dict[str, List[Tuple[str, str]]] = field(default_factory=lambda: {
        "Winter": [("2023-01-01", "2023-02-28"), ("2023-12-01", "2023-12-31")],
        "Pre-Monsoon": [("2023-03-01", "2023-05-31")],
        "Monsoon": [("2023-06-01", "2023-09-30")],
        "Post-Monsoon": [("2023-10-01", "2023-11-30")],
    })

    def get_season(self, dt) -> str:
        """Deterministically map a datetime or date string to its Delhi season."""
        import pandas as pd
        month = pd.to_datetime(dt).month
        return self.MONTH_TO_SEASON.get(month, "Unknown")


# Dataset Provenance Status Standards
class ProvenanceStatus:
    VERIFIED_AUTHENTIC = "VERIFIED_AUTHENTIC"
    VERIFIED_DERIVED_FROM_AUTHENTIC = "VERIFIED_DERIVED_FROM_AUTHENTIC"
    UNVERIFIED = "UNVERIFIED"
    SYNTHETIC = "SYNTHETIC"
    MISSING = "MISSING"
    FAILED_VALIDATION = "FAILED_VALIDATION"


@dataclass(frozen=True)
class QualityThresholds:
    """Satellite QA and observation filtering parameters."""
    SENTINEL5P_QA_MIN: float = 0.50     # Standard TROPOMI QA threshold (0.5 for cloud-tolerant, 0.75 strict)
    MODIS_AOD_QA_FLAG: str = "cloud_free"
    MIN_GROUND_VALIDITY_HOURS: int = 16  # Minimum hourly readings per day for valid CPCB daily average


# National AQI (NAQI) Breakpoints (CPCB India Standards)
NAQI_BREAKPOINTS = {
    "Good": (0, 50),
    "Satisfactory": (51, 100),
    "Moderate": (101, 200),
    "Poor": (201, 300),
    "Very Poor": (301, 400),
    "Severe": (401, 500),
}

# Instantiate global config objects
SPATIAL = SpatialConfig()
TEMPORAL = TemporalConfig()
QUALITY = QualityThresholds()
