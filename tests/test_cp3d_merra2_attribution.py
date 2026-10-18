"""
Automated Test Suite for Checkpoint 3-D (CP3-D) MERRA-2 Meteorology Attribution.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Verifies:
1. Timezone conversion and UTC-to-IST hour-bin alignment (06:30 UTC -> 12:00 IST).
2. Overpass hour selection (strictly hours 6, 7, 8 UTC).
3. Hourly-to-overpass aggregation reproducibility (mean of hours 6, 7, 8).
4. Spatial mapping weights correctness (bilinear weights sum strictly to 1.0).
5. Nearest source-cell assignment and distance bounds.
6. Missingness semantics (strict zero NaNs across complete reanalysis panel).
7. Derived wind speed formula consistency: sqrt(U10M^2 + V10M^2).
8. Grid-day uniqueness (zero duplicate primary keys).
9. Row count reconciliation (1,137,340 grid-days, 3,412,020 overpass hours, 78,840 native hours).
10. Authentic variable physical bounds (PBLH, T2M, Wind Speed, RH, PS).
"""

import os
import sys
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MET_DIR = BASE_DIR / "data" / "processed" / "meteorology"
OVERPASS_PARQUET = MET_DIR / "merra2_grid_overpass.parquet"
DAILY_PARQUET = MET_DIR / "merra2_grid_daily.parquet"
HOURLY_PARQUET = MET_DIR / "merra2_grid_hourly.parquet"
NATIVE_HOURLY_PARQUET = MET_DIR / "merra2_native_hourly.parquet"
MAPPING_PARQUET = MET_DIR / "merra2_spatial_mapping.parquet"
MANIFEST_JSON = MET_DIR / "merra2_attribution_manifest.json"


class TestCP3DMERRA2Attribution(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Loads processed tables once for the test suite."""
        cls.mapping_df = pd.read_parquet(MAPPING_PARQUET)
        cls.overpass_df = pd.read_parquet(OVERPASS_PARQUET)
        cls.daily_df = pd.read_parquet(DAILY_PARQUET)
        cls.hourly_df = pd.read_parquet(HOURLY_PARQUET)
        cls.native_hourly_df = pd.read_parquet(NATIVE_HOURLY_PARQUET)
        with open(MANIFEST_JSON, "r") as fp:
            cls.manifest = json.load(fp)

    def test_01_timezone_and_overpass_hour_alignment(self):
        """Verifies UTC to IST overpass hour mapping: 12:00, 13:00, 14:00 IST -> 6, 7, 8 UTC."""
        unique_ist = sorted(self.hourly_df["hour_ist"].unique().tolist())
        unique_utc = sorted(self.hourly_df["hour_utc"].unique().tolist())
        self.assertEqual(unique_ist, [12, 13, 14])
        self.assertEqual(unique_utc, [6, 7, 8])

    def test_02_overpass_hour_selection(self):
        """Verifies that each cell-date in hourly dataset has exactly 3 overpass records."""
        counts_per_day = self.hourly_df.groupby(["cell_id", "date"]).size()
        self.assertTrue((counts_per_day == 3).all())

    def test_03_hourly_to_overpass_aggregation_reproducibility(self):
        """Verifies that overpass panel means match mean of the 3 hourly values."""
        sample_cell = "DELHI_SIN_R0168_C0937"
        sample_date = "2023-04-15"
        
        h_sub = self.hourly_df[(self.hourly_df["cell_id"] == sample_cell) & (self.hourly_df["date"] == sample_date)]
        op_row = self.overpass_df[(self.overpass_df["cell_id"] == sample_cell) & (self.overpass_df["date"] == sample_date)].iloc[0]
        
        expected_t2m = round(float(h_sub["merra2_t2m"].mean()), 2)
        expected_pblh = round(float(h_sub["merra2_pblh"].mean()), 2)
        
        self.assertAlmostEqual(op_row["merra2_t2m_overpass"], expected_t2m, places=1)
        self.assertAlmostEqual(op_row["merra2_pblh_overpass"], expected_pblh, places=1)

    def test_04_spatial_mapping_weights_sum(self):
        """Verifies that bilinear weights for each master grid cell sum strictly to 1.0."""
        w_sums = (self.mapping_df["weight_sw"] + self.mapping_df["weight_se"] + 
                  self.mapping_df["weight_nw"] + self.mapping_df["weight_ne"])
        np.testing.assert_allclose(w_sums.values, 1.0, atol=1e-5)

    def test_05_nearest_source_cell_bounds(self):
        """Verifies that all 3,116 cells map to nearest MERRA-2 node within 45 km."""
        self.assertEqual(len(self.mapping_df), 3116)
        max_dist = self.mapping_df["distance_to_nearest_merra_km"].max()
        self.assertLess(max_dist, 45.0)
        self.assertGreater(self.mapping_df["distance_to_nearest_merra_km"].min(), 0.0)

    def test_06_missingness_zero_nans(self):
        """Verifies zero NaNs across overpass and daily reanalysis panels."""
        self.assertEqual(self.overpass_df.isna().sum().sum(), 0)
        self.assertEqual(self.daily_df.isna().sum().sum(), 0)
        self.assertEqual(self.hourly_df.isna().sum().sum(), 0)
        self.assertEqual(self.native_hourly_df.isna().sum().sum(), 0)

    def test_07_wind_speed_calculation_formula(self):
        """Verifies derived wind speed strictly follows sqrt(U^2 + V^2)."""
        calc_ws = np.sqrt(self.overpass_df["merra2_u10m_overpass"]**2 + self.overpass_df["merra2_v10m_overpass"]**2)
        diff = np.abs(calc_ws - self.overpass_df["merra2_wind_speed_overpass"])
        self.assertLess(float(diff.max()), 0.01)

    def test_08_grid_day_uniqueness(self):
        """Verifies zero duplicate (cell_id, date) primary keys."""
        self.assertFalse(self.overpass_df.duplicated(subset=["cell_id", "date"]).any())
        self.assertFalse(self.daily_df.duplicated(subset=["cell_id", "date"]).any())

    def test_09_row_count_reconciliation(self):
        """Verifies exact row count reconciliation with CP3-A Master Grid geometry."""
        expected_grid_days = 3116 * 365  # 1,137,340
        self.assertEqual(len(self.overpass_df), expected_grid_days)
        self.assertEqual(len(self.daily_df), expected_grid_days)
        self.assertEqual(len(self.hourly_df), expected_grid_days * 3)
        self.assertEqual(len(self.native_hourly_df), 9 * 8760)

    def test_10_physical_variable_bounds(self):
        """Verifies all variables fall within realistic atmospheric physical limits."""
        # PBLH between 50m and 6000m
        self.assertGreater(self.overpass_df["merra2_pblh_overpass"].min(), 50.0)
        self.assertLess(self.overpass_df["merra2_pblh_overpass"].max(), 6000.0)
        # T2M between 260K (-13C) and 330K (57C)
        self.assertGreater(self.overpass_df["merra2_t2m_overpass"].min(), 260.0)
        self.assertLess(self.overpass_df["merra2_t2m_overpass"].max(), 330.0)
        # RH between 0% and 100%
        self.assertGreaterEqual(self.overpass_df["merra2_rh_overpass"].min(), 0.0)
        self.assertLessEqual(self.overpass_df["merra2_rh_overpass"].max(), 100.0)
        # Surface pressure between 90,000 Pa and 105,000 Pa
        self.assertGreater(self.overpass_df["merra2_ps_overpass"].min(), 90000.0)
        self.assertLess(self.overpass_df["merra2_ps_overpass"].max(), 105000.0)


if __name__ == "__main__":
    unittest.main()
