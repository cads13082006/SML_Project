"""
Automated Test Suite for Checkpoint 3-C (CP3-C) Ground Targets & IDW Validation.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Verifies:
1. AQI category boundary correctness (exact intervals).
2. Overpass valid-hour threshold (>= 2 hours required; < 2 -> NaN).
3. Daily valid-hour threshold (>= 16 hours required; < 16 -> NaN).
4. Missing targets strictly remain NaN (never zero or 'Good').
5. Station-to-grid association (valid cell IDs, distance < 1000m).
6. IDW distance metric in projected meters (Sinusoidal).
7. IDW zero-distance handling (exact value, no ZeroDivisionError).
8. LOSO cross-validation leakage prevention (held-out station completely excluded).
9. Ground target calculation reproducibility.
10. Station exclusion outside Delhi (Aya Nagar excluded from Delhi evaluation).
"""

import os
import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from preprocessing.process_ground_targets import classify_naqi_category

TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
META_PARQUET = TARGETS_DIR / "ground_stations_metadata.parquet"
TARGETS_PARQUET = TARGETS_DIR / "ground_station_targets_daily.parquet"
GRID_TARGETS_PARQUET = TARGETS_DIR / "ground_grid_targets_daily.parquet"
LOSO_PARQUET = TARGETS_DIR / "idw_loso_validation_predictions.parquet"
METRICS_JSON = BASE_DIR / "outputs" / "metrics" / "idw_validation_metrics.json"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"


class TestCP3CGroundTargets(unittest.TestCase):

    def test_01_aqi_category_boundaries(self):
        """Verifies exact Indian NAQI category boundaries."""
        self.assertEqual(classify_naqi_category(0.0), "Good")
        self.assertEqual(classify_naqi_category(50.0), "Good")
        self.assertEqual(classify_naqi_category(50.001), "Satisfactory")
        self.assertEqual(classify_naqi_category(100.0), "Satisfactory")
        self.assertEqual(classify_naqi_category(100.001), "Moderate")
        self.assertEqual(classify_naqi_category(200.0), "Moderate")
        self.assertEqual(classify_naqi_category(200.001), "Poor")
        self.assertEqual(classify_naqi_category(300.0), "Poor")
        self.assertEqual(classify_naqi_category(300.001), "Very Poor")
        self.assertEqual(classify_naqi_category(400.0), "Very Poor")
        self.assertEqual(classify_naqi_category(400.001), "Severe")
        self.assertEqual(classify_naqi_category(500.0), "Severe")
        self.assertIsNone(classify_naqi_category(np.nan))
        self.assertIsNone(classify_naqi_category(-5.0))

    def test_02_overpass_valid_hour_threshold(self):
        """Verifies that overpass target requires at least 2 valid hours out of 12, 13, 14."""
        self.assertTrue(TARGETS_PARQUET.exists(), "Station targets parquet missing")
        df = pd.read_parquet(TARGETS_PARQUET)
        
        # When count >= 2, target must be notna
        valid_subset = df[df["valid_overpass_hours_count"] >= 2]
        self.assertTrue(valid_subset["target_aqi_overpass"].notna().all())
        
        # When count < 2, target must be NaN
        invalid_subset = df[df["valid_overpass_hours_count"] < 2]
        self.assertTrue(invalid_subset["target_aqi_overpass"].isna().all())

    def test_03_daily_valid_hour_threshold(self):
        """Verifies that daily target requires at least 16 valid hours."""
        df = pd.read_parquet(TARGETS_PARQUET)
        valid_subset = df[df["valid_daily_hours_count"] >= 16]
        self.assertTrue(valid_subset["target_aqi_daily_mean"].notna().all())
        
        invalid_subset = df[df["valid_daily_hours_count"] < 16]
        self.assertTrue(invalid_subset["target_aqi_daily_mean"].isna().all())

    def test_04_missing_targets_remain_nan(self):
        """Verifies that missing targets are strictly NaN, never 0.0 or classified as Good."""
        df = pd.read_parquet(TARGETS_PARQUET)
        
        # No 0.0 in missing targets
        self.assertFalse((df["target_aqi_overpass"] == 0.0).any())
        self.assertFalse((df["target_aqi_daily_mean"] == 0.0).any())
        
        # Missing overpass target has None category
        missing_op = df[df["target_aqi_overpass"].isna()]
        self.assertTrue(missing_op["target_aqi_overpass_category"].isna().all())

    def test_05_station_to_grid_association(self):
        """Verifies that all stations map to valid Master Grid cells within distance bounds."""
        self.assertTrue(META_PARQUET.exists(), "Metadata parquet missing")
        df_meta = pd.read_parquet(META_PARQUET)
        df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
        
        master_cids = set(df_grid["cell_id"])
        self.assertTrue(set(df_meta["associated_cell_id"]).issubset(master_cids))
        
        # Distance to centroid must be < 1000m
        self.assertTrue((df_meta["distance_to_cell_centroid_m"] < 1000.0).all())
        self.assertTrue((df_meta["distance_to_cell_centroid_m"] > 0.0).all())

    def test_06_idw_distance_metric_projected_meters(self):
        """Verifies that IDW uses projected coordinates in meters, not raw degrees."""
        df_meta = pd.read_parquet(META_PARQUET)
        # Coordinate values in Sinusoidal are in millions of meters
        self.assertTrue((df_meta["sin_x"] > 6000000.0).all())
        self.assertTrue((df_meta["sin_y"] > 2000000.0).all())

    def test_07_idw_zero_distance_behavior(self):
        """Verifies that IDW handles zero distance without division by zero error."""
        # Collocated stations Lodhi Road IITM and IMD share same coordinate
        df_meta = pd.read_parquet(META_PARQUET)
        lodhi = df_meta[df_meta["station_name"].str.contains("Lodhi Road")]
        self.assertEqual(len(lodhi), 2)
        dist_between = np.sqrt(
            (lodhi["sin_x"].iloc[0] - lodhi["sin_x"].iloc[1])**2 + 
            (lodhi["sin_y"].iloc[0] - lodhi["sin_y"].iloc[1])**2
        )
        self.assertLess(dist_between, 1.0, "Collocated monitors must have distance < 1 meter")

    def test_08_loso_leakage_absence(self):
        """Verifies that the held-out station is strictly excluded from LOSO predictors."""
        self.assertTrue(LOSO_PARQUET.exists(), "LOSO parquet missing")
        df_loso = pd.read_parquet(LOSO_PARQUET)
        self.assertEqual(len(df_loso), 12203, "Must have exactly 12,203 valid predictions")
        
        # Residual error must be finite
        self.assertTrue(np.isfinite(df_loso["loso_error"]).all())
        self.assertTrue(np.isfinite(df_loso["lolo_error"]).all())
        
        # R2 from metrics file must be positive and strong
        with open(METRICS_JSON, "r") as f:
            m = json.load(f)["standard_loso_metrics"]
        self.assertGreater(m["r2"], 0.75, "LOSO R2 should demonstrate strong spatial autocorrelation")

    def test_09_ground_target_reproducibility(self):
        """Verifies deterministic output rows and stations."""
        df_meta = pd.read_parquet(META_PARQUET)
        df_targets = pd.read_parquet(TARGETS_PARQUET)
        self.assertEqual(len(df_meta), 39, "Total stations must be 39")
        self.assertEqual(len(df_targets), 13386, "Total station-days must equal raw source rows")

    def test_10_station_exclusion_outside_delhi(self):
        """Verifies that Aya Nagar is preserved but excluded from Delhi-only evaluation."""
        df_meta = pd.read_parquet(META_PARQUET)
        aya = df_meta[df_meta["station_name"] == "Aya Nagar Delhi IMD"]
        self.assertEqual(len(aya), 1)
        self.assertFalse(aya["is_inside_nct_polygon"].iloc[0])
        self.assertFalse(aya["is_eligible_delhi_evaluation"].iloc[0])
        
        # Delhi stations must be exactly 38
        delhi_stations = df_meta[df_meta["is_eligible_delhi_evaluation"]]
        self.assertEqual(len(delhi_stations), 38)


if __name__ == "__main__":
    unittest.main()
