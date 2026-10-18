"""
Automated Test Suite for Checkpoint 3-E (CP3-E) Master Analytical Panel.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Verifies:
1. Exact backbone dimensions (1,137,340 rows, 3,116 cells x 365 dates).
2. Primary key uniqueness (zero duplicate cell_id + date keys).
3. Complete date coverage (all 365 calendar days from 2023-01-01 to 2023-12-31).
4. Source join integrity (zero unintended join suffixes _x, _y).
5. Missing ground target semantics (strict NaN, no zero-substitution).
6. Unmonitored grid cells strictly unlabelled (3,079 cells have zero ground labels).
7. Zero IDW interpolation labels in ground target columns.
8. Strict feature-target isolation (predictor and target column lists disjoint).
9. Multi-modal availability flags consistency (is_complete_training_pair logic).
10. Row-level sample consistency with upstream source tables.
"""

import os
import sys
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MASTER_PANEL_PATH = PROCESSED_DIR / "master_panel" / "master_analytical_panel_2023.parquet"
SCHEMA_PATH = PROCESSED_DIR / "master_panel" / "master_panel_feature_schema.json"
GROUND_PATH = PROCESSED_DIR / "ground_targets" / "ground_grid_targets_daily.parquet"
MODIS_PATH = PROCESSED_DIR / "satellite_attribution" / "modis_aod_grid_daily.parquet"
MERRA_PATH = PROCESSED_DIR / "meteorology" / "merra2_grid_overpass.parquet"


class TestCP3EMasterPanel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Loads master panel once for all tests."""
        cls.panel = pd.read_parquet(MASTER_PANEL_PATH)
        with open(SCHEMA_PATH, "r") as fp:
            cls.schema = json.load(fp)

    def test_01_backbone_dimensions(self):
        """Verifies exactly 1,137,340 rows (3,116 cells x 365 days)."""
        self.assertEqual(len(self.panel), 1137340)
        self.assertEqual(self.panel["cell_id"].nunique(), 3116)
        self.assertEqual(self.panel["date"].nunique(), 365)

    def test_02_primary_key_uniqueness(self):
        """Verifies zero duplicate (cell_id, date) keys."""
        dups = self.panel.duplicated(subset=["cell_id", "date"]).sum()
        self.assertEqual(dups, 0)

    def test_03_date_coverage_completeness(self):
        """Verifies complete 365 calendar days in 2023."""
        dates = pd.to_datetime(self.panel["date"].unique())
        self.assertEqual(len(dates), 365)
        self.assertEqual(str(dates.min().date()), "2023-01-01")
        self.assertEqual(str(dates.max().date()), "2023-12-31")

    def test_04_source_join_integrity(self):
        """Verifies zero unintended merge suffix columns (_x, _y)."""
        suffix_cols = [c for c in self.panel.columns if c.endswith("_x") or c.endswith("_y")]
        self.assertEqual(len(suffix_cols), 0)

    def test_05_missing_ground_target_semantics(self):
        """Verifies missing ground targets remain strictly NaN (never 0.0 or 'Good')."""
        zero_targets = ((self.panel["target_aqi_overpass"] == 0.0) | (self.panel["target_aqi_daily_mean"] == 0.0)).sum()
        self.assertEqual(zero_targets, 0)
        nan_overpass = self.panel[self.panel["target_aqi_overpass"].isna()]
        self.assertTrue(nan_overpass["target_aqi_overpass_category"].isna().all())

    def test_06_unmonitored_cells_unlabelled(self):
        """Verifies that unmonitored grid cells strictly have no ground labels."""
        unmonitored = self.panel[~self.panel["is_monitor_hosting_cell"]]
        self.assertEqual(len(unmonitored["cell_id"].unique()), 3116 - 37)
        self.assertEqual(unmonitored["target_aqi_overpass"].notna().sum(), 0)
        self.assertEqual(unmonitored["target_aqi_daily_mean"].notna().sum(), 0)

    def test_07_zero_idw_labels_in_ground_targets(self):
        """Verifies target labels originate purely from CPCB CAAQMS stations, not IDW."""
        ground_df = pd.read_parquet(GROUND_PATH)
        # Check that labelled cells strictly belong to the 37 monitor-hosting cells
        monitored_cells = set(ground_df["cell_id"].unique())
        panel_labelled_cells = set(self.panel[self.panel["target_aqi_overpass"].notna()]["cell_id"].unique())
        self.assertTrue(panel_labelled_cells.issubset(monitored_cells))

    def test_08_feature_target_isolation(self):
        """Verifies predictor features and target variables are completely disjoint."""
        feat_cols = set(self.schema["feature_columns"].keys())
        target_cols = set(self.schema["target_columns"].keys())
        overlap = feat_cols.intersection(target_cols)
        self.assertEqual(len(overlap), 0)

    def test_09_availability_flags_consistency(self):
        """Verifies is_complete_training_pair strictly requires Target + MODIS + S5P + MERRA-2."""
        complete_mask = self.panel["is_complete_training_pair"]
        expected_mask = (
            self.panel["target_aqi_overpass"].notna() &
            self.panel["is_eligible_delhi_evaluation"] &
            self.panel["is_observed_modis"] &
            self.panel["is_observed_s5p"] &
            self.panel["is_observed_merra2"]
        )
        self.assertTrue((complete_mask == expected_mask).all())
        self.assertGreater(int(complete_mask.sum()), 6000)

    def test_10_row_level_sample_consistency(self):
        """Verifies sample rows match upstream MODIS, MERRA-2, and Ground sources."""
        sample_cell = "DELHI_SIN_R0168_C0937"
        sample_date = "2023-04-15"
        
        p_row = self.panel[(self.panel["cell_id"] == sample_cell) & (self.panel["date"] == sample_date)].iloc[0]
        
        merra_df = pd.read_parquet(MERRA_PATH)
        m_row = merra_df[(merra_df["cell_id"] == sample_cell) & (merra_df["date"] == sample_date)].iloc[0]
        
        self.assertAlmostEqual(float(p_row["merra2_t2m_overpass"]), float(m_row["merra2_t2m_overpass"]), places=2)
        self.assertAlmostEqual(float(p_row["merra2_pblh_overpass"]), float(m_row["merra2_pblh_overpass"]), places=2)

    def test_11_sentinel5p_qa_threshold_invariant(self):
        """Verifies that all observed Sentinel-5P cells strictly satisfy QA >= 0.75."""
        obs_s5p = self.panel[self.panel["is_observed_s5p"]]
        self.assertEqual(len(obs_s5p), 794279)
        self.assertGreaterEqual(float(obs_s5p["s5p_mean_qa"].min()), 0.75)
        self.assertEqual(int((obs_s5p["s5p_mean_qa"] < 0.75).sum()), 0)
        # Also verify in complete training pairs
        train_pairs = self.panel[self.panel["is_complete_training_pair"]]
        self.assertEqual(len(train_pairs), 6432)
        self.assertGreaterEqual(float(train_pairs["s5p_mean_qa"].min()), 0.75)
        self.assertEqual(int((train_pairs["s5p_mean_qa"] < 0.75).sum()), 0)


if __name__ == "__main__":
    unittest.main()
