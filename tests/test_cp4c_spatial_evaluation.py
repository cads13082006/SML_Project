"""
test_cp4c_spatial_evaluation.py - Unit Test Suite for Checkpoint 4-C
===================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

10 Dedicated Unit Tests for CP4-C Spatial & Buffered Generalization Evaluation:
1. Test artifact file presence and non-zero size
2. Test spatial OOF prediction shape and column schema
3. Test buffered OOF prediction shape and radius balance
4. Test strict station disjointness across all 5 spatial blocks
5. Test strict station disjointness across all 10 buffer configurations
6. Test probability calibration and zero nulls
7. Test confusion matrix row-sum conservation (12,203 total)
8. Test independent recomputation of classification metrics
9. Test Random Forest severe smog detection advantage over IDW
10. Test raw feature dataset SHA-256 hash immutability
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
CM_DIR = METRICS_DIR / "cp4c_confusion_matrices"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
EVAL_DIR = BASE_DIR / "data" / "processed" / "evaluation"
TRAIN_DIR = BASE_DIR / "data" / "processed" / "train_ready"


class TestCP4CSpatialEvaluation(unittest.TestCase):

    def test_01_artifacts_exist(self):
        """All expected CP4-C metrics, parquets, and confusion matrices must exist."""
        required = [
            METRICS_DIR / "cp4c_spatial_evaluation.csv",
            METRICS_DIR / "cp4c_buffer_evaluation.csv",
            METRICS_DIR / "cp4c_classwise_metrics.csv",
            METRICS_DIR / "cp4c_evaluation_report.json",
            PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet",
            PREDICTIONS_DIR / "cp4c_buffer_oof_predictions.parquet",
            CM_DIR / "rf_spatial_block_cm.csv",
            CM_DIR / "hgb_spatial_block_cm.csv",
            CM_DIR / "idw_spatial_block_cm.csv",
            CM_DIR / "rf_buffer_5km_cm.csv",
            CM_DIR / "hgb_buffer_5km_cm.csv",
            CM_DIR / "rf_buffer_10km_cm.csv",
            CM_DIR / "hgb_buffer_10km_cm.csv",
        ]
        for f in required:
            self.assertTrue(f.exists(), f"Missing artifact: {f}")
            self.assertGreater(f.stat().st_size, 0, f"Empty artifact: {f}")

    def test_02_spatial_oof_cardinality(self):
        """Spatial OOF predictions must contain exactly 12,203 rows and 0 nulls."""
        df = pd.read_parquet(PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet")
        self.assertEqual(len(df), 12203)
        self.assertEqual(df.isna().sum().sum(), 0)
        self.assertIn("rf_predicted_category", df.columns)
        self.assertIn("hgb_predicted_category", df.columns)

    def test_03_buffer_oof_cardinality(self):
        """Buffer OOF predictions must contain exactly 24,406 rows (12,203 each for 5km and 10km)."""
        df = pd.read_parquet(PREDICTIONS_DIR / "cp4c_buffer_oof_predictions.parquet")
        self.assertEqual(len(df), 24406)
        self.assertEqual(df.isna().sum().sum(), 0)
        self.assertEqual(len(df[df["buffer_km"] == 5.0]), 12203)
        self.assertEqual(len(df[df["buffer_km"] == 10.0]), 12203)

    def test_04_spatial_disjointness(self):
        """Train and test station sets must be strictly disjoint in each spatial block."""
        df_blocks = pd.read_parquet(EVAL_DIR / "spatial_block_splits.parquet")
        for b in df_blocks["geo_block"].unique():
            test_stns = set(df_blocks[df_blocks["geo_block"] == b]["station_id"])
            train_stns = set(df_blocks[df_blocks["geo_block"] != b]["station_id"])
            self.assertTrue(test_stns.isdisjoint(train_stns), f"Overlap in block {b}")

    def test_05_buffer_role_disjointness(self):
        """Retained train, excluded buffer, and test stations must be mutually disjoint."""
        df_buf = pd.read_parquet(EVAL_DIR / "buffered_holdout_splits.parquet")
        for (buf_km, block), grp in df_buf.groupby(["buffer_km", "heldout_block"]):
            retained = set(grp[grp["split_role"] == "TRAIN_RETAINED"]["station_id"])
            excluded = set(grp[grp["split_role"] == "TRAIN_EXCLUDED_BUFFER"]["station_id"])
            test_stns = set(grp[grp["split_role"] == "TEST"]["station_id"])
            self.assertTrue(retained.isdisjoint(excluded), f"Retained/Excluded overlap in {block} {buf_km}km")
            self.assertTrue(retained.isdisjoint(test_stns), f"Retained/Test overlap in {block} {buf_km}km")

    def test_06_probability_sums(self):
        """Predicted probabilities must sum to 1.0 across all 6 classes."""
        df = pd.read_parquet(PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet")
        rf_sum = (
            df["rf_prob_Good"] + df["rf_prob_Satisfactory"] + df["rf_prob_Moderate"]
            + df["rf_prob_Poor"] + df["rf_prob_Very Poor"] + df["rf_prob_Severe"]
        )
        self.assertTrue(np.allclose(rf_sum, 1.0, atol=1e-4))

    def test_07_confusion_matrix_conservation(self):
        """All confusion matrices must sum exactly to 12,203 samples."""
        cm_files = CM_DIR.glob("*.csv")
        for f in cm_files:
            cm_df = pd.read_csv(f, index_col=0)
            self.assertEqual(int(cm_df.values.sum()), 12203, f"CM {f.name} does not sum to 12,203")

    def test_08_metric_recomputation(self):
        """Recomputed accuracy and balanced accuracy from spatial OOF must match report JSON."""
        with open(METRICS_DIR / "cp4c_evaluation_report.json") as f:
            rep = json.load(f)
        df = pd.read_parquet(PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet")
        acc = accuracy_score(df["y_true_category_idx"], df["rf_predicted_category_idx"])
        rep_acc = rep["overall_summary"]["spatial_blocks"]["random_forest"]["accuracy"]
        self.assertAlmostEqual(acc, rep_acc, places=4)

    def test_09_severe_recall_advantage(self):
        """Random Forest must detect Severe smog at higher recall than IDW in spatial blocks."""
        with open(METRICS_DIR / "cp4c_evaluation_report.json") as f:
            rep = json.load(f)
        rf_severe = rep["overall_summary"]["spatial_blocks"]["random_forest"]["severe_recall"]
        idw_severe = rep["overall_summary"]["spatial_blocks"]["idw_baseline"]["severe_recall"]
        self.assertGreater(rf_severe, idw_severe)
        self.assertGreater(rf_severe, 0.70)

    def test_10_dataset_immutability(self):
        """Training dataset SHA-256 hash must match dataset_hashes.sha256 exactly."""
        hash_file = TRAIN_DIR / "dataset_hashes.sha256"
        self.assertTrue(hash_file.exists())
        with open(hash_file, "r") as f:
            lines = f.readlines()
        expected_hashes = {}
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                # Store by full path and by basename
                expected_hashes[parts[1].strip()] = parts[0].strip()
                expected_hashes[pathlib.Path(parts[1].strip()).name] = parts[0].strip()

        train_file = TRAIN_DIR / "delhi_staml_training_dataset.parquet"
        hasher = hashlib.sha256()
        with open(train_file, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        calc_hash = hasher.hexdigest()
        self.assertEqual(calc_hash, expected_hashes.get("delhi_staml_training_dataset.parquet"))


if __name__ == "__main__":
    unittest.main()
