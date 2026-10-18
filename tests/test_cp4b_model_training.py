"""
test_cp4b_model_training.py - Unit Tests for Checkpoint 4-B Model Training Deliverables
======================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Validates:
1. Physical existence and sizes of serialized model artifacts (.joblib).
2. Fitted attributes of Random Forest and HistGradientBoosting classifiers.
3. Out-Of-Fold predictions integrity (12,203 rows, 0 nulls, probabilities sum to 1.0).
4. Exact reproduction of Accuracy, Balanced Accuracy, and Macro-F1 metrics.
5. Confusion matrix row sums matching true ground class support.
6. Severe smog episode recall sensitivity (>= 70%).
7. Gini feature importance distribution across all 46 canonical features.
8. Bit-for-bit immutability of frozen CP3-G datasets.
"""

import hashlib
import json
import pathlib
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

from src.models.model_protocol import (
    BASE_DIR,
    AQI_CATEGORIES,
    CATEGORY_TO_INT,
    TARGET_COLUMN_CAT,
    TARGET_COLUMN_CONT,
    FOLD_COLUMN,
    STATION_ID_COLUMN,
)


class TestCP4BModelTraining(unittest.TestCase):
    """Test suite for CP4-B model training deliverables."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = BASE_DIR / "outputs" / "models"
        cls.artifacts_dir = cls.models_dir / "artifacts"
        cls.rf_oof_path = cls.models_dir / "rf_oof_predictions.parquet"
        cls.hgb_oof_path = cls.models_dir / "hgb_oof_predictions.parquet"
        cls.fi_path = cls.models_dir / "rf_feature_importance.csv"
        cls.train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"

        cls.df_rf_oof = pd.read_parquet(cls.rf_oof_path)
        cls.df_hgb_oof = pd.read_parquet(cls.hgb_oof_path)
        cls.df_fi = pd.read_csv(cls.fi_path)

    def test_01_model_files_exist_on_disk(self):
        """Verify that all 12 model artifacts (.joblib) exist and meet size thresholds."""
        rf_full = self.artifacts_dir / "rf_full_model.joblib"
        hgb_full = self.artifacts_dir / "hgb_full_model.joblib"
        self.assertTrue(rf_full.exists(), "rf_full_model.joblib is missing")
        self.assertTrue(hgb_full.exists(), "hgb_full_model.joblib is missing")
        self.assertGreater(rf_full.stat().st_size, 40_000_000)  # ~70 MB
        self.assertGreater(hgb_full.stat().st_size, 1_000_000)   # ~1.3 MB

        for fold in range(5):
            rf_f = self.artifacts_dir / f"rf_fold_{fold}.joblib"
            hgb_f = self.artifacts_dir / f"hgb_fold_{fold}.joblib"
            self.assertTrue(rf_f.exists(), f"rf_fold_{fold}.joblib missing")
            self.assertTrue(hgb_f.exists(), f"hgb_fold_{fold}.joblib missing")
            self.assertGreater(rf_f.stat().st_size, 40_000_000)
            self.assertGreater(hgb_f.stat().st_size, 2_000_000)

    def test_02_models_fitted_attributes(self):
        """Verify that models load cleanly and have valid fitted attributes."""
        rf = joblib.load(self.artifacts_dir / "rf_full_model.joblib")
        hgb = joblib.load(self.artifacts_dir / "hgb_full_model.joblib")

        rf_clf = rf.named_steps["classifier"]
        hgb_clf = hgb.named_steps["classifier"]

        self.assertEqual(len(rf_clf.classes_), 6)
        self.assertEqual(len(hgb_clf.classes_), 6)
        self.assertEqual(rf_clf.n_features_in_, 46)
        self.assertEqual(hgb_clf.n_features_in_, 46)
        self.assertEqual(len(rf_clf.estimators_), 200)

    def test_03_oof_predictions_cardinality_and_nulls(self):
        """Verify 12,203 rows and 0 null predictions in OOF parquet files."""
        self.assertEqual(len(self.df_rf_oof), 12203)
        self.assertEqual(len(self.df_hgb_oof), 12203)
        self.assertEqual(self.df_rf_oof["predicted_category"].isnull().sum(), 0)
        self.assertEqual(self.df_hgb_oof["predicted_category"].isnull().sum(), 0)
        self.assertEqual(self.df_rf_oof["predicted_category_int"].isnull().sum(), 0)
        self.assertEqual(self.df_hgb_oof["predicted_category_int"].isnull().sum(), 0)

    def test_04_probabilities_sum_to_one(self):
        """Verify that predicted probabilities sum to 1.0 for all samples."""
        prob_cols = [f"prob_{cat}" for cat in AQI_CATEGORIES]
        for col in prob_cols:
            self.assertIn(col, self.df_rf_oof.columns)
            self.assertIn(col, self.df_hgb_oof.columns)

        rf_sums = self.df_rf_oof[prob_cols].sum(axis=1)
        hgb_sums = self.df_hgb_oof[prob_cols].sum(axis=1)

        self.assertTrue(np.allclose(rf_sums, 1.0))
        self.assertTrue(np.allclose(hgb_sums, 1.0))

    def test_05_reproduced_metrics_rf(self):
        """Verify that Random Forest OOF accuracy is ~65.5% and Macro-F1 is ~0.607."""
        y_true = self.df_rf_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
        y_pred = self.df_rf_oof["predicted_category_int"].values

        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        self.assertAlmostEqual(acc, 0.6547, places=3)
        self.assertAlmostEqual(bal_acc, 0.6291, places=3)
        self.assertAlmostEqual(macro_f1, 0.6066, places=3)

    def test_06_confusion_matrix_shape_and_support(self):
        """Verify that confusion matrix row sums match authentic CPCB class counts."""
        y_true = self.df_rf_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
        y_pred = self.df_rf_oof["predicted_category_int"].values
        cm = confusion_matrix(y_true, y_pred, labels=range(6))

        self.assertEqual(cm.shape, (6, 6))
        expected_support = [344, 2069, 5232, 1800, 1893, 865]
        self.assertEqual(cm.sum(axis=1).tolist(), expected_support)
        self.assertEqual(cm.sum(), 12203)

    def test_07_severe_event_sensitivity(self):
        """Verify that Random Forest and HistGradientBoosting achieve >= 70% recall on Severe events."""
        y_true_rf = self.df_rf_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
        y_pred_rf = self.df_rf_oof["predicted_category_int"].values
        cm_rf = confusion_matrix(y_true_rf, y_pred_rf, labels=range(6))
        rf_severe_recall = cm_rf[5, 5] / 865
        self.assertGreaterEqual(rf_severe_recall, 0.70)
        self.assertAlmostEqual(rf_severe_recall, 0.7850, places=3)

        y_true_hgb = self.df_hgb_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
        y_pred_hgb = self.df_hgb_oof["predicted_category_int"].values
        cm_hgb = confusion_matrix(y_true_hgb, y_pred_hgb, labels=range(6))
        hgb_severe_recall = cm_hgb[5, 5] / 865
        self.assertGreaterEqual(hgb_severe_recall, 0.70)
        self.assertAlmostEqual(hgb_severe_recall, 0.7121, places=3)

    def test_08_feature_importance_validity(self):
        """Verify feature importance has 46 rows, sums to 1.0, and positive values."""
        self.assertEqual(len(self.df_fi), 46)
        self.assertAlmostEqual(float(self.df_fi["importance"].sum()), 1.0, places=4)
        self.assertTrue((self.df_fi["importance"] >= 0).all())
        top_feature = self.df_fi.iloc[0]["feature"]
        self.assertIn(top_feature, ["cos_doy", "merra2_qv2m_overpass", "merra2_rh_overpass"])

    def test_09_fold_coverage_completeness(self):
        """Verify all 5 folds are present with exact expected observation counts."""
        fold_counts = self.df_rf_oof[FOLD_COLUMN].value_counts().sort_index()
        self.assertEqual(len(fold_counts), 5)
        self.assertEqual(fold_counts[0], 2509)
        self.assertEqual(fold_counts[1], 2357)
        self.assertEqual(fold_counts[2], 2444)
        self.assertEqual(fold_counts[3], 2334)
        self.assertEqual(fold_counts[4], 2559)

    def test_10_frozen_dataset_immutability(self):
        """Verify that training dataset SHA-256 hash matches the CP3-G frozen hash."""
        train_bytes = self.train_path.read_bytes()
        actual_hash = hashlib.sha256(train_bytes).hexdigest()
        expected_hash = "fef9acdaea2fb34071f4c701f5f388784f14d5ffdb46fbd6a5aa7a85c9ba8b81"
        self.assertEqual(actual_hash, expected_hash, "Frozen dataset was modified!")


if __name__ == "__main__":
    unittest.main()
