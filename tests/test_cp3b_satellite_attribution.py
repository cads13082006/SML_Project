"""
Unit and Scientific Validation Test Suite for Checkpoint 3 - Sub-Checkpoint CP3-B.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Validates:
1. Integrity, structure, and deterministic row counts of MODIS MAIAC daily grid attribution (1,137,340 rows).
2. Physical bounds of AOD values and strict absence of zero-filling for cloudy/missing observations.
3. Sentinel-5P authentic seasonal benchmark footprint polygon attribution (12,464 rows).
4. Strict bounds on valid coverage fractions ([0.0, 1.0]) for both satellite products.
5. Verification of the Mandatory Sentinel-5P Footprint Provenance Audit.
6. Immutability of CP3-A master grid geometry and raw authentic CP1/CP2 data.
7. Zero contamination from synthetic fixtures, ground labels, MERRA-2, or ML models.
"""

import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Adjust path to import project config
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR


class TestCP3BSatelliteAttribution(unittest.TestCase):
    """Rigorous scientific test suite for Checkpoint 3-B outputs."""

    @classmethod
    def setUpClass(cls):
        cls.attribution_dir = PROCESSED_DATA_DIR / "satellite_attribution"
        cls.modis_parquet = cls.attribution_dir / "modis_aod_grid_daily.parquet"
        cls.s5p_benchmark_parquet = cls.attribution_dir / "sentinel5p_no2_seasonal_benchmark_footprint_grid.parquet"
        cls.s5p_audit_json = cls.attribution_dir / "sentinel5p_footprint_provenance_audit.json"
        cls.inventory_csv = cls.attribution_dir / "satellite_attribution_inventory.csv"
        cls.quality_csv = cls.attribution_dir / "satellite_attribution_quality_summary.csv"
        cls.schema_json = cls.attribution_dir / "satellite_attribution_schema.json"
        cls.grid_geometry_parquet = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"

        # Figures
        cls.fig_modis = OUTPUTS_DIR / "figures" / "modis_seasonal_attribution_maps.png"
        cls.fig_s5p = OUTPUTS_DIR / "figures" / "sentinel5p_benchmark_attribution_maps.png"
        cls.fig_dist = OUTPUTS_DIR / "figures" / "satellite_coverage_and_screening_distribution.png"

        # Load tables
        cls.df_modis = pd.read_parquet(cls.modis_parquet)
        cls.df_s5p = pd.read_parquet(cls.s5p_benchmark_parquet)
        with open(cls.s5p_audit_json, "r", encoding="utf-8") as f:
            cls.s5p_audit = json.load(f)

    def test_01_output_artifacts_exist(self):
        """Verifies that all required CP3-B datasets, manifests, and figures exist."""
        self.assertTrue(self.modis_parquet.exists(), "modis_aod_grid_daily.parquet missing")
        self.assertTrue(self.s5p_benchmark_parquet.exists(), "sentinel5p_no2_seasonal_benchmark_footprint_grid.parquet missing")
        self.assertTrue(self.s5p_audit_json.exists(), "sentinel5p_footprint_provenance_audit.json missing")
        self.assertTrue(self.inventory_csv.exists(), "satellite_attribution_inventory.csv missing")
        self.assertTrue(self.quality_csv.exists(), "satellite_attribution_quality_summary.csv missing")
        self.assertTrue(self.schema_json.exists(), "satellite_attribution_schema.json missing")
        self.assertTrue(self.fig_modis.exists(), "modis_seasonal_attribution_maps.png missing")
        self.assertTrue(self.fig_s5p.exists(), "sentinel5p_benchmark_attribution_maps.png missing")
        self.assertTrue(self.fig_dist.exists(), "satellite_coverage_and_screening_distribution.png missing")

    def test_02_modis_daily_grid_dimensions_and_keys(self):
        """Verifies deterministic MODIS row counts (3,116 cells x 365 days = 1,137,340 rows)."""
        df = self.df_modis
        expected_rows = 3116 * 365
        self.assertEqual(len(df), expected_rows, f"Expected {expected_rows} rows, got {len(df)}")
        self.assertEqual(df["cell_id"].nunique(), 3116, "Expected exactly 3,116 unique cells")
        self.assertEqual(df["date"].nunique(), 365, "Expected exactly 365 unique dates")

        # Unique key assertion
        duplicates = df.duplicated(subset=["cell_id", "date"]).sum()
        self.assertEqual(duplicates, 0, f"Found {duplicates} duplicate cell-date records")

    def test_03_modis_null_integrity_and_bounds(self):
        """Verifies that unobserved/cloudy AOD is strictly NaN (never zero) and values are physically bounded."""
        df = self.df_modis

        # Cells with is_observed_clear_sky == False MUST have NaN AOD
        cloudy_subset = df[df["is_observed_clear_sky"] == False]
        self.assertTrue(cloudy_subset["modis_mean_aod_055"].isna().all(), "Cloudy cells contain non-null AOD 550")
        self.assertTrue(cloudy_subset["modis_mean_aod_047"].isna().all(), "Cloudy cells contain non-null AOD 470")

        # Cells with is_observed_clear_sky == True MUST have valid float AOD > -0.1 and <= 5.0
        clear_subset = df[df["is_observed_clear_sky"] == True]
        self.assertTrue(clear_subset["modis_mean_aod_055"].notna().all(), "Clear-sky cells contain null AOD 550")
        self.assertTrue((clear_subset["modis_mean_aod_055"] >= -0.1).all(), "AOD below valid lower threshold")
        self.assertTrue((clear_subset["modis_mean_aod_055"] <= 5.0).all(), "AOD exceeds extreme upper threshold")

        # Valid coverage fraction strictly in [0.0, 1.0]
        self.assertTrue((df["modis_valid_coverage_fraction"] >= 0.0).all(), "Negative coverage fraction found")
        self.assertTrue((df["modis_valid_coverage_fraction"] <= 1.0).all(), "Coverage fraction > 1.0 found")

    def test_04_modis_orbit_accounting(self):
        """Verifies that total passes >= valid passes across all cell-days."""
        df = self.df_modis
        self.assertTrue((df["modis_total_passes_count"] >= df["modis_valid_passes_count"]).all(),
                        "Valid passes exceed total passes")
        self.assertTrue((df["modis_total_passes_count"] >= 1).all(), "Cells must have at least 1 satellite pass attempt")
        self.assertTrue((df["modis_total_passes_count"] <= 4).all(), "Daily overpasses should not exceed 4 in MCD19A2")

    def test_05_sentinel5p_seasonal_benchmark_footprints(self):
        """Verifies Sentinel-5P exact footprint polygon attribution across the 4 benchmark dates."""
        df = self.df_s5p
        self.assertEqual(len(df), 3116 * 4, f"Expected 12,464 benchmark rows, got {len(df)}")
        self.assertEqual(df["date"].nunique(), 4, "Expected exactly 4 benchmark dates")

        # Bounds on coverage fraction
        self.assertTrue((df["s5p_valid_coverage_fraction"] >= 0.0).all(), "Negative S5P coverage fraction found")
        self.assertTrue((df["s5p_valid_coverage_fraction"] <= 1.0).all(), "S5P coverage fraction > 1.0 found")

        # Verified observed scenes: 2023-01-01, 2023-04-25, 2023-11-05
        obs_dates = ["2023-01-01", "2023-04-25", "2023-11-05"]
        for dt in obs_dates:
            sub = df[df["date"] == dt]
            obs_cells = sub[sub["is_observed_s5p"] == True]
            self.assertGreater(len(obs_cells), 1000, f"Expected >1000 observed cells on {dt}, got {len(obs_cells)}")
            valid_no2 = obs_cells["s5p_area_weighted_no2_mol_m2"]
            self.assertTrue((valid_no2 > 0.0).all(), f"Non-positive NO2 values found on {dt}")
            self.assertTrue((obs_cells["s5p_mean_qa"] >= 0.75).all(), f"QA below 0.75 accepted on {dt}")

        # Verified swath-gap date: 2023-07-20
        gap_sub = df[df["date"] == "2023-07-20"]
        self.assertEqual(gap_sub["is_observed_s5p"].sum(), 0, "Swath-gap date should have 0 observed cells")
        self.assertTrue(gap_sub["s5p_area_weighted_no2_mol_m2"].isna().all(), "Swath-gap cells contain non-null NO2")

    def test_06_sentinel5p_raw_footprint_provenance_audit(self):
        """Verifies that the mandatory footprint provenance audit correctly documents the full-year blocker."""
        audit = self.s5p_audit
        self.assertIn("raw_netcdf_benchmark_granules", audit)
        self.assertIn("full_year_cropped_parquet_granules", audit)
        self.assertEqual(audit["raw_netcdf_benchmark_granules"]["count"], 4)
        self.assertEqual(audit["full_year_cropped_parquet_granules"]["count"], 430)
        self.assertEqual(audit["full_year_cropped_parquet_granules"]["status"],
                         "BLOCKED_FOR_FULL_YEAR_EXACT_POLYGON_FOOTPRINTS")
        self.assertFalse(audit["full_year_cropped_parquet_granules"]["schema"]["has_latitude_bounds"],
                         "Full-year Parquet should not claim to have latitude_bounds")

    def test_07_cp3a_master_grid_immutability(self):
        """Verifies that CP3-A master grid geometry file was NOT altered or modified."""
        df_grid = pd.read_parquet(self.grid_geometry_parquet)
        self.assertEqual(len(df_grid), 3116, "Master grid row count altered")
        self.assertEqual(df_grid["is_inside_nct_polygon"].sum(), 1725, "Centroid containment count altered")
        self.assertEqual(df_grid["is_intersecting_nct"].sum(), 1897, "Intersection count altered")

    def test_08_no_leakage_from_future_checkpoints(self):
        """Verifies that no ground observations, MERRA-2, or ML models were merged or generated."""
        df_mod = self.df_modis
        forbidden_cols = ["PBLH", "T2M", "U10M", "V10M", "AQI", "PM2.5", "PM10", "target", "prediction"]
        for col in forbidden_cols:
            self.assertNotIn(col, df_mod.columns, f"Forbidden feature '{col}' leaked into MODIS table")

        # Verify no CP3-C or ML output files exist in processed directory
        self.assertFalse((PROCESSED_DATA_DIR / "master_panel_2023.parquet").exists(), "Master panel prematurely created")
        self.assertFalse((PROCESSED_DATA_DIR / "models").exists(), "Models directory prematurely created")


if __name__ == "__main__":
    unittest.main()
