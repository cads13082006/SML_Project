"""
test_cp4_target_reconciliation.py - Unit Test Suite for CP4 Target Label Reconciliation
========================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Verifies that CP4-B and CP4-C utilize strictly identical ground-truth target labels
across all 12,203 authentic observation rows with zero mismatches.
"""

import json
import pathlib
import unittest

import numpy as np
import pandas as pd

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "processed" / "train_ready"
MODELS_DIR = BASE_DIR / "outputs" / "models"
PRED_DIR = BASE_DIR / "outputs" / "predictions"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
CM_DIR = METRICS_DIR / "cp4c_confusion_matrices"

CANONICAL_SUPPORTS = {
    "Moderate": 5232,
    "Satisfactory": 2069,
    "Very Poor": 1893,
    "Poor": 1800,
    "Severe": 865,
    "Good": 344,
}


class TestCP4TargetReconciliation(unittest.TestCase):

    def test_01_canonical_dataset_distribution(self):
        """Authoritative frozen training dataset must have exact canonical distribution."""
        df = pd.read_parquet(TRAIN_DIR / "delhi_staml_training_dataset.parquet")
        self.assertEqual(len(df), 12203)
        counts = df["target_aqi_overpass_category"].value_counts().to_dict()
        self.assertEqual(counts, CANONICAL_SUPPORTS)

    def test_02_cp4b_rf_target_parity(self):
        """CP4-B Random Forest OOF predictions must have exact canonical distribution."""
        df = pd.read_parquet(MODELS_DIR / "rf_oof_predictions.parquet")
        self.assertEqual(len(df), 12203)
        counts = df["target_aqi_overpass_category"].value_counts().to_dict()
        self.assertEqual(counts, CANONICAL_SUPPORTS)

    def test_03_cp4b_hgb_target_parity(self):
        """CP4-B HistGradientBoosting OOF predictions must have exact canonical distribution."""
        df = pd.read_parquet(MODELS_DIR / "hgb_oof_predictions.parquet")
        self.assertEqual(len(df), 12203)
        counts = df["target_aqi_overpass_category"].value_counts().to_dict()
        self.assertEqual(counts, CANONICAL_SUPPORTS)

    def test_04_cp4c_spatial_target_parity(self):
        """CP4-C Spatial OOF predictions must have exact canonical distribution."""
        df = pd.read_parquet(PRED_DIR / "cp4c_spatial_oof_predictions.parquet")
        self.assertEqual(len(df), 12203)
        counts = df["target_aqi_overpass_category"].value_counts().to_dict()
        self.assertEqual(counts, CANONICAL_SUPPORTS)

    def test_05_cp4c_buffer_target_parity(self):
        """CP4-C Buffer OOF predictions (5km & 10km) must both have exact canonical distribution."""
        df = pd.read_parquet(PRED_DIR / "cp4c_buffer_oof_predictions.parquet")
        self.assertEqual(len(df), 24406)
        counts_5k = df[df["buffer_km"] == 5.0]["target_aqi_overpass_category"].value_counts().to_dict()
        counts_10k = df[df["buffer_km"] == 10.0]["target_aqi_overpass_category"].value_counts().to_dict()
        self.assertEqual(counts_5k, CANONICAL_SUPPORTS)
        self.assertEqual(counts_10k, CANONICAL_SUPPORTS)

    def test_06_row_level_join_zero_mismatches(self):
        """Merging CP4-B and CP4-C rows on (station_id, date) must have 0 disagreements."""
        df_b = pd.read_parquet(MODELS_DIR / "rf_oof_predictions.parquet")
        df_c = pd.read_parquet(PRED_DIR / "cp4c_spatial_oof_predictions.parquet")
        merged = pd.merge(df_b, df_c, on=["station_id", "date"], suffixes=("_b", "_c"))
        self.assertEqual(len(merged), 12203)

        cat_diffs = (merged["target_aqi_overpass_category_b"] != merged["target_aqi_overpass_category_c"]).sum()
        self.assertEqual(cat_diffs, 0)

        val_diffs = np.abs(merged["target_aqi_overpass_b"] - merged["target_aqi_overpass_c"]).max()
        self.assertAlmostEqual(val_diffs, 0.0, places=4)

    def test_07_confusion_matrix_row_sum_parity(self):
        """Confusion matrix row sums must match [344, 2069, 5232, 1800, 1893, 865]."""
        expected_row_sums = [344, 2069, 5232, 1800, 1893, 865]

        # CP4-B RF
        with open(MODELS_DIR / "rf_station_grouped_metrics.json") as f:
            m_b = json.load(f)
        cm_b = np.array(m_b["overall_oof_metrics"]["confusion_matrix"])
        self.assertEqual(cm_b.sum(axis=1).tolist(), expected_row_sums)

        # CP4-C Spatial RF CM
        cm_c = pd.read_csv(CM_DIR / "rf_spatial_block_cm.csv", index_col=0)
        self.assertEqual(cm_c.values.sum(axis=1).tolist(), expected_row_sums)

    def test_08_reconciliation_report_validity(self):
        """Reconciliation report JSON must exist and verify status."""
        rep_path = METRICS_DIR / "cp4_target_reconciliation_report.json"
        self.assertTrue(rep_path.exists())
        with open(rep_path) as f:
            rep = json.load(f)
        self.assertEqual(rep["status"], "RECONCILED_AND_CONFIRMED_IDENTICAL")
        self.assertEqual(rep["row_level_comparison"]["category_disagreements_cp4b_vs_cp4c"], 0)


if __name__ == "__main__":
    unittest.main()
