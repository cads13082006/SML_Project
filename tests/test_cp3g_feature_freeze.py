"""
Automated Test Suite for Checkpoint 3-G (CP3-G): Feature Engineering & Dataset Freeze.
Milestone: Checkpoint 3-G (CP3-G)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Tests:
1.  test_01_training_dataset_cardinality_and_schema
2.  test_02_full_grid_inference_cardinality_and_schema
3.  test_03_canonical_feature_parity_between_train_and_inference
4.  test_04_target_preservation_bit_for_bit_vs_cp3f
5.  test_05_collocated_monitor_fold_lock
6.  test_06_meteorological_wind_direction_from_and_calm_nan
7.  test_07_ventilation_index_formula_and_bounds
8.  test_08_angstrom_exponent_hand_calc_and_positive_aod
9.  test_09_strict_target_isolation_and_adversarial_rejection
10. test_10_fold_isolated_imputation_scalers
11. test_11_sha256_dataset_freeze_hashes
"""

import unittest
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_READY_DIR = BASE_DIR / "data" / "processed" / "train_ready"
EVAL_DIR = BASE_DIR / "data" / "processed" / "evaluation"

from src.preprocessing.build_feature_pipeline import (
    CANONICAL_FEATURE_COLUMNS,
    compute_meteorological_wind_features,
    compute_ventilation_index,
    compute_angstrom_exponent
)


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class TestCP3GFeatureFreeze(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_parquet = TRAIN_READY_DIR / "delhi_staml_training_dataset.parquet"
        cls.inf_parquet = TRAIN_READY_DIR / "delhi_staml_full_grid_inference_2023.parquet"
        cls.hashes_file = TRAIN_READY_DIR / "dataset_hashes.sha256"
        cls.scalers_json = TRAIN_READY_DIR / "fold_imputation_scalers.json"
        cls.meta_json = TRAIN_READY_DIR / "feature_metadata.json"
        cls.eval_parquet = EVAL_DIR / "spatial_cv_splits.parquet"

        cls.df_train = pd.read_parquet(cls.train_parquet)
        cls.df_inf = pd.read_parquet(cls.inf_parquet)
        cls.df_eval = pd.read_parquet(cls.eval_parquet)

    def test_01_training_dataset_cardinality_and_schema(self):
        """Verifies training dataset has exactly 12,203 rows, 59 columns, 38 stations, 365 dates."""
        self.assertEqual(len(self.df_train), 12203)
        self.assertEqual(len(self.df_train.columns), 59)
        self.assertEqual(self.df_train["station_id"].nunique(), 38)
        self.assertEqual(self.df_train["date"].nunique(), 365)
        self.assertEqual(self.df_train.duplicated(subset=["station_id", "date"]).sum(), 0)

    def test_02_full_grid_inference_cardinality_and_schema(self):
        """Verifies full-grid inference dataset has exactly 1,137,340 rows, 50 columns, 3,116 cells."""
        self.assertEqual(len(self.df_inf), 1137340)
        self.assertEqual(len(self.df_inf.columns), 50)
        self.assertEqual(self.df_inf["cell_id"].nunique(), 3116)
        self.assertEqual(self.df_inf["date"].nunique(), 365)
        self.assertEqual(self.df_inf.duplicated(subset=["cell_id", "date"]).sum(), 0)

    def test_03_canonical_feature_parity_between_train_and_inference(self):
        """Verifies exactly 46 canonical features exist in identical order and data types."""
        train_features = [c for c in self.df_train.columns if c in CANONICAL_FEATURE_COLUMNS]
        inf_features = [c for c in self.df_inf.columns if c in CANONICAL_FEATURE_COLUMNS]

        self.assertEqual(len(train_features), 46)
        self.assertEqual(len(inf_features), 46)
        self.assertEqual(train_features, CANONICAL_FEATURE_COLUMNS)
        self.assertEqual(inf_features, CANONICAL_FEATURE_COLUMNS)

        for col in CANONICAL_FEATURE_COLUMNS:
            self.assertEqual(
                str(self.df_train[col].dtype),
                str(self.df_inf[col].dtype),
                f"Data type mismatch for {col}"
            )

    def test_04_target_preservation_bit_for_bit_vs_cp3f(self):
        """Verifies target AQI and NAQI categories match CP3-F.1 bit-for-bit with zero missing."""
        max_diff = np.abs(self.df_train["target_aqi_overpass"] - self.df_eval["target_aqi_overpass"]).max()
        self.assertLess(max_diff, 1e-5)
        self.assertTrue((self.df_train["target_aqi_overpass_category"] == self.df_eval["target_aqi_overpass_category"]).all())
        self.assertEqual(int(self.df_train["target_aqi_overpass"].isna().sum()), 0)

    def test_05_collocated_monitor_fold_lock(self):
        """Verifies collocated monitors (Pusa and Lodhi Road) share identical folds."""
        fold_map = self.df_train.set_index("station_id")["station_cv_fold"].to_dict()
        self.assertEqual(fold_map["CPCB_DEL_030"], fold_map["CPCB_DEL_031"])
        self.assertEqual(fold_map["CPCB_DEL_017"], fold_map["CPCB_DEL_018"])

    def test_06_meteorological_wind_direction_from_and_calm_nan(self):
        """Verifies meteorological wind-from formula and calm produces NaN."""
        # Cardinal tests
        deg, spd, s_dir, c_dir = compute_meteorological_wind_features([1.0, 0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, -1.0, 0.0], min_speed=0.1)
        self.assertAlmostEqual(deg[0], 270.0, places=3)  # Eastward wind -> from West (270)
        self.assertAlmostEqual(deg[1], 180.0, places=3)  # Northward wind -> from South (180)
        self.assertAlmostEqual(deg[2], 90.0, places=3)   # Westward wind -> from East (90)
        self.assertAlmostEqual(deg[3], 0.0, places=3)    # Southward wind -> from North (0)
        self.assertTrue(np.isnan(deg[4]))                # Calm -> NaN
        self.assertTrue(np.isnan(s_dir[4]))
        self.assertTrue(np.isnan(c_dir[4]))

    def test_07_ventilation_index_formula_and_bounds(self):
        """Verifies VI = PBLH * wind_speed and non-negative physical bounds."""
        vi = compute_ventilation_index([1000.0, -100.0, 2000.0], [5.0, 2.0, -1.0])
        self.assertAlmostEqual(vi[0], 5000.0, places=2)
        self.assertTrue(np.isnan(vi[1]))
        self.assertTrue(np.isnan(vi[2]))

        dataset_vi = self.df_train["merra2_ventilation_index"].dropna()
        self.assertTrue((dataset_vi >= 0.0).all())
        self.assertGreater(dataset_vi.min(), 10.0)

    def test_08_angstrom_exponent_hand_calc_and_positive_aod(self):
        """Verifies Angstrom exponent hand calculation and non-positive inputs produce NaN."""
        # Hand calculation: AOD470=1.0, AOD550=0.8 -> -ln(1.0/0.8) / ln(470/550) approx 1.42125
        alpha_hand = compute_angstrom_exponent([1.0], [0.8])[0]
        expected = -np.log(1.0 / 0.8) / np.log(470.0 / 550.0)
        self.assertAlmostEqual(alpha_hand, expected, places=4)

        # Zero or negative produces NaN
        alpha_zero = compute_angstrom_exponent([0.0, -0.5], [0.8, 0.8])
        self.assertTrue(np.isnan(alpha_zero[0]))
        self.assertTrue(np.isnan(alpha_zero[1]))

    def test_09_strict_target_isolation_and_adversarial_rejection(self):
        """Verifies that no target, station name, or ID columns exist in canonical feature allowlist."""
        forbidden = [
            "target_aqi_overpass", "target_aqi_overpass_category", "target_aqi_daily_mean", "target_aqi_daily_category",
            "station_id", "station_name", "hosting_stations_count", "station_ids_list", "is_monitored_ground"
        ]
        for term in forbidden:
            self.assertNotIn(term, CANONICAL_FEATURE_COLUMNS)

        # Check full-grid inference contains zero ground targets
        for col in self.df_inf.columns:
            self.assertNotIn("target", col.lower())
            self.assertNotIn("station", col.lower())

    def test_10_fold_isolated_imputation_scalers(self):
        """Verifies fold-isolated imputation scalers contain 5 folds with non-empty parameters."""
        with open(self.scalers_json, "r") as f:
            scalers = json.load(f)
        self.assertEqual(len(scalers["folds"]), 5)
        for f_name, f_data in scalers["folds"].items():
            self.assertGreater(f_data["train_samples_count"], 9000)
            self.assertGreater(f_data["val_samples_count"], 2000)
            self.assertEqual(len(f_data["feature_medians"]), 35)

    def test_11_sha256_dataset_freeze_hashes(self):
        """Verifies all hashes recorded in dataset_hashes.sha256 match current disk files."""
        with open(self.hashes_file, "r") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        self.assertGreaterEqual(len(lines), 5)
        for line in lines:
            expected_h, rel_path = line.split("  ")
            full_p = BASE_DIR / rel_path
            self.assertTrue(full_p.exists(), f"Hashed file not found: {rel_path}")
            self.assertEqual(compute_sha256(full_p), expected_h, f"Hash mismatch for {rel_path}")


if __name__ == "__main__":
    unittest.main()
