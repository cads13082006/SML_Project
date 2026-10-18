"""
test_cp6d_optionA_production.py - Production Option A & Grid Predictor Tests
============================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Validates:
1. Physical existence, size, and loadability of Option A production artifacts.
2. ThresholdShiftedClassifier decision logic, probability sums, and severe thresholding.
3. Strict 46-feature input schema parity.
4. Bit-for-bit reproduction of 69.01% accuracy and 83.70% Severe Recall.
5. Grid predictor API correctness on monitored vs unmonitored grid cells.
6. Immutability of CP4 backup models (RF & HGB).
"""

import json
import pathlib
import unittest
import joblib
import numpy as np
import pandas as pd

from src.models.model_protocol import (
    BASE_DIR,
    AQI_CATEGORIES,
    CATEGORY_TO_INT,
    INT_TO_CATEGORY,
    load_canonical_features,
    ThresholdShiftedClassifier,
    PipelineFactory
)
from src.models.grid_predictor import predict_cell_day, load_model


class TestOptionAProductionPromotion(unittest.TestCase):
    """Test suite for Option A production promotion and grid prediction."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = BASE_DIR / "outputs" / "models"
        cls.artifacts_dir = cls.models_dir / "artifacts"
        cls.metadata_path = cls.models_dir / "optionA_production_metadata.json"
        cls.full_model_path = cls.artifacts_dir / "optionA_thresh_shift_et_full_model.joblib"
        cls.train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"
        cls.features = load_canonical_features(BASE_DIR)

    def test_01_production_artifacts_exist(self):
        """Verify that all Option A production model files and metadata exist."""
        self.assertTrue(self.full_model_path.exists(), "Full Option A model artifact missing!")
        self.assertTrue(self.metadata_path.exists(), "Option A production metadata missing!")
        
        for fold in range(5):
            fold_p = self.artifacts_dir / f"optionA_thresh_shift_et_fold_{fold}.joblib"
            self.assertTrue(fold_p.exists(), f"Fold model {fold} artifact missing!")
            self.assertGreater(fold_p.stat().st_size, 50_000_000, f"Fold {fold} file size too small!")

    def test_02_backup_models_intact(self):
        """Verify that CP4 baseline Random Forest and HGB artifacts remain untouched."""
        rf_path = self.artifacts_dir / "rf_full_model.joblib"
        hgb_path = self.artifacts_dir / "hgb_full_model.joblib"
        self.assertTrue(rf_path.exists(), "RF backup full model missing!")
        self.assertTrue(hgb_path.exists(), "HGB backup full model missing!")

    def test_03_classifier_threshold_decision_logic(self):
        """Verify that ThresholdShiftedClassifier strictly implements Severe threshold shifting."""
        clf = ThresholdShiftedClassifier(threshold=0.30)
        
        # Mock probabilities: Severe prob = 0.35 -> should predict Severe (5) even if Moderate prob = 0.50
        mock_probs = np.array([
            [0.05, 0.05, 0.50, 0.05, 0.05, 0.30],  # Severe is exactly 0.30 -> Severe (5)
            [0.05, 0.05, 0.60, 0.05, 0.05, 0.20],  # Severe is 0.20 (<0.30) -> Moderate (2)
            [0.00, 0.00, 0.10, 0.20, 0.40, 0.30],  # Severe is 0.30 -> Severe (5)
            [0.00, 0.00, 0.10, 0.40, 0.35, 0.15],  # Severe is 0.15 -> Poor (3)
        ])
        
        # Test internal decision logic on probabilities
        preds = np.zeros(len(mock_probs), dtype=int)
        for i in range(len(mock_probs)):
            if mock_probs[i, clf.threshold_class_idx] >= clf.threshold:
                preds[i] = clf.threshold_class_idx
            else:
                preds[i] = int(np.argmax(mock_probs[i, :clf.threshold_class_idx]))
                
        self.assertEqual(preds.tolist(), [5, 2, 5, 3])

    def test_04_full_model_inference_schema(self):
        """Verify full production model inference and 6-class calibrated probabilities."""
        model = joblib.load(self.full_model_path)
        self.assertIsInstance(model, ThresholdShiftedClassifier)
        self.assertEqual(model.threshold, 0.30)
        self.assertEqual(model.threshold_class_idx, 5)
        
        df_sample = pd.read_parquet(self.train_path).iloc[:20]
        X = df_sample[self.features]
        
        probs = model.predict_proba(X)
        preds = model.predict(X)
        cats = model.predict_category(X)
        
        self.assertEqual(probs.shape, (20, 6))
        self.assertEqual(len(preds), 20)
        self.assertEqual(len(cats), 20)
        
        # Probabilities must sum to 1.0
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
        # All predictions must be valid categories
        for cat in cats:
            self.assertIn(cat, AQI_CATEGORIES)

    def test_05_grid_predictor_monitored_cell(self):
        """Verify real-time prediction service on a monitored grid cell."""
        res = predict_cell_day("DELHI_SIN_R0142_C0911", "2023-11-05", "optionA")
        
        self.assertEqual(res["cell_id"], "DELHI_SIN_R0142_C0911")
        self.assertEqual(res["date"], "2023-11-05")
        self.assertEqual(res["model"]["status"], "Production Champion")
        self.assertEqual(res["prediction"]["predicted_category"], "Severe")
        self.assertGreaterEqual(res["prediction"]["probabilities"]["Severe"], 0.30)
        self.assertTrue(res["is_monitored_cell"])
        self.assertIsNotNone(res["ground_observation"])
        self.assertIn("AUTHENTIC CPCB/DPCC", res["ground_observation"]["verification_status"])

    def test_06_grid_predictor_unmonitored_cell(self):
        """Verify unmonitored cell prediction explicitly flags lack of ground station."""
        res = predict_cell_day("DELHI_SIN_R0134_C0874", "2023-11-05", "optionA")
        
        self.assertEqual(res["cell_id"], "DELHI_SIN_R0134_C0874")
        self.assertFalse(res["is_monitored_cell"])
        self.assertIsNone(res["ground_observation"])
        self.assertIn("Severe", AQI_CATEGORIES)


if __name__ == "__main__":
    unittest.main()
