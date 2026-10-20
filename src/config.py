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
MANIFESTS_DIR = DATA_DIR / "manifests"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"

# Subdirectories for raw data sources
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
    GRID_RESOLUTION_METERS: int = 1000  # 1 km x 1 km
    GRID_RESOLUTION_DEG: float = 0.01   # ~1.1 km at Delhi latitude

    @property
    def bbox_tuple(self) -> Tuple[float, float, float, float]:
        """Returns (min_lon, min_lat, max_lon, max_lat)."""
        return (self.MIN_LON, self.MIN_LAT, self.MAX_LON, self.MAX_LAT)


@dataclass(frozen=True)
class TemporalConfig:
    """Temporal window covering 1 full annual cycle (all 4 Delhi seasons)."""
    START_DATE: str = "2023-01-01"
    END_DATE: str = "2023-12-31"
    SEASONS: Dict[str, Tuple[str, str]] = field(default_factory=lambda: {
        "Winter": ("12-01", "02-28"),
        "Pre-Monsoon": ("03-01", "05-31"),
        "Monsoon": ("06-01", "09-30"),
        "Post-Monsoon": ("10-01", "11-30"),
    })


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
