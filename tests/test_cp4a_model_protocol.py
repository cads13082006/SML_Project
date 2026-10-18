"""
test_cp4a_model_protocol.py - Unit Tests for Checkpoint 4-A Model Protocol & Readiness
=====================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Validates:
1. Canonical feature count (46) and strict isolation from targets/station metadata.
2. 6-class NAQI target mappings and breakpoint adherence.
3. Collocation invariant: Pusa and Lodhi Road monitors locked in identical folds.
4. PipelineFactory instantiation, fold-isolated imputation, and native NaN handling.
5. Multiclass metric calculators and confusion matrix generators.
6. Adversarial leakage rejection.
"""

import json
import pathlib
import unittest

import numpy as np
import pandas as pd

from src.models.model_protocol import (
    BASE_DIR,
    DEFAULT_RANDOM_SEED,
    AQI_CATEGORIES,
    CATEGORY_TO_INT,
    INT_TO_CATEGORY,
    TARGET_COLUMN_CAT,
    TARGET_COLUMN_CONT,
    FOLD_COLUMN,
    STATION_ID_COLUMN,
    load_canonical_features,
    PipelineFactory,
    calculate_multiclass_metrics,
    verify_feature_isolation,
)


class TestCP4AModelProtocol(unittest.TestCase):
    """Test suite for CP4-A ML readiness and model protocol."""

    @classmethod
    def setUpClass(cls):
        cls.train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"
        cls.config_path = BASE_DIR / "configs" / "cp4_model_config.json"
        cls.canonical_features = load_canonical_features(BASE_DIR)
        cls.df_train = pd.read_parquet(cls.train_path)

    def test_01_canonical_features_count_and_types(self):
        """Verify exactly 46 canonical features are loaded and present in training data."""
        self.assertEqual(len(self.canonical_features), 46)
        for feat in self.canonical_features:
            self.assertIn(feat, self.df_train.columns)

    def test_02_strict_feature_isolation(self):
        """Verify canonical features contain zero target, station, IDW, or fold leakage."""
        is_clean, leaked = verify_feature_isolation(self.df_train, self.canonical_features)
        self.assertTrue(is_clean, f"Target or station metadata leaked in features: {leaked}")
        self.assertEqual(len(leaked), 0)

    def test_03_target_category_mapping(self):
        """Verify bidirectional mapping of 6 NAQI categories."""
        self.assertEqual(len(AQI_CATEGORIES), 6)
        self.assertEqual(len(CATEGORY_TO_INT), 6)
        self.assertEqual(len(INT_TO_CATEGORY), 6)
        for i, cat in enumerate(AQI_CATEGORIES):
            self.assertEqual(CATEGORY_TO_INT[cat], i)
            self.assertEqual(INT_TO_CATEGORY[i], cat)

    def test_04_target_distribution_and_zero_nulls(self):
        """Verify 12,203 samples with zero null targets across 6 classes."""
        self.assertEqual(len(self.df_train), 12203)
        self.assertEqual(self.df_train[TARGET_COLUMN_CAT].isnull().sum(), 0)
        self.assertEqual(self.df_train[TARGET_COLUMN_CONT].isnull().sum(), 0)
        counts = self.df_train[TARGET_COLUMN_CAT].value_counts()
        self.assertEqual(len(counts), 6)
        # Check specific verified sample counts
        self.assertEqual(counts["Good"], 344)
        self.assertEqual(counts["Satisfactory"], 2069)
        self.assertEqual(counts["Moderate"], 5232)
        self.assertEqual(counts["Poor"], 1800)
        self.assertEqual(counts["Very Poor"], 1893)
        self.assertEqual(counts["Severe"], 865)

    def test_05_cpcb_naqi_breakpoint_bounds(self):
        """Verify that continuous target AQI strictly respects NAQI categorical breakpoints."""
        bp_ranges = {
            "Good": (0.0, 50.0),
            "Satisfactory": (50.1, 100.0),
            "Moderate": (100.1, 200.0),
            "Poor": (200.1, 300.0),
            "Very Poor": (300.1, 400.0),
            "Severe": (400.1, 500.0),
        }
        for cat, (b_min, b_max) in bp_ranges.items():
            vals = self.df_train.loc[self.df_train[TARGET_COLUMN_CAT] == cat, TARGET_COLUMN_CONT]
            self.assertGreaterEqual(vals.min(), b_min - 0.2)
            self.assertLessEqual(vals.max(), b_max + 0.2)

    def test_06_collocation_lock_invariant(self):
        """Verify Pusa and Lodhi Road collocated monitors are locked strictly into single folds."""
        pusa_folds = self.df_train[self.df_train["station_name"].str.contains("pusa", case=False, na=False)][FOLD_COLUMN].unique()
        lodhi_folds = self.df_train[self.df_train["station_name"].str.contains("lodhi", case=False, na=False)][FOLD_COLUMN].unique()
        self.assertEqual(len(pusa_folds), 1, "Pusa collocated stations are split across multiple folds!")
        self.assertEqual(len(lodhi_folds), 1, "Lodhi Road collocated stations are split across multiple folds!")
        self.assertEqual(pusa_folds[0], 4)
        self.assertEqual(lodhi_folds[0], 2)

    def test_07_pipeline_factory_instantiation(self):
        """Verify PipelineFactory instantiates Random Forest and HistGradientBoosting pipelines."""
        rf_pipe = PipelineFactory.create_model_pipeline("rf", seed=DEFAULT_RANDOM_SEED)
        self.assertIn("imputer", rf_pipe.named_steps)
        self.assertIn("classifier", rf_pipe.named_steps)

        hgb_pipe = PipelineFactory.create_model_pipeline("hgb", seed=DEFAULT_RANDOM_SEED)
        self.assertIn("classifier", hgb_pipe.named_steps)

    def test_08_multiclass_metrics_calculation(self):
        """Verify calculate_multiclass_metrics produces accurate accuracy, F1, and confusion matrix."""
        y_true = np.array([0, 1, 2, 3, 4, 5, 2, 2])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 2, 1])  # 7 / 8 correct
        metrics = calculate_multiclass_metrics(y_true, y_pred)

        self.assertAlmostEqual(metrics["accuracy"], 7 / 8, places=4)
        self.assertIn("macro_f1", metrics)
        self.assertIn("balanced_accuracy", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertEqual(len(metrics["confusion_matrix"]), 6)
        self.assertEqual(len(metrics["per_class"]), 6)

    def test_09_fold_isolated_pipeline_fit_predict(self):
        """Verify fold-isolated training and prediction with probability output summing to 1."""
        train_slice = self.df_train[self.df_train[FOLD_COLUMN] != 0].head(100)
        test_slice = self.df_train[self.df_train[FOLD_COLUMN] == 0].head(25)

        X_tr = train_slice[self.canonical_features]
        y_tr = train_slice[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
        X_te = test_slice[self.canonical_features]

        # Test HistGradientBoosting with native NaNs
        hgb_pipe = PipelineFactory.create_model_pipeline(
            "hgb", params={"max_iter": 5, "random_state": DEFAULT_RANDOM_SEED}
        )
        hgb_pipe.fit(X_tr, y_tr)
        preds = hgb_pipe.predict(X_te)
        probs = hgb_pipe.predict_proba(X_te)

        self.assertEqual(len(preds), 25)
        self.assertEqual(probs.shape, (25, len(np.unique(y_tr))))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))

    def test_10_adversarial_target_leakage_rejection(self):
        """Verify that injecting a target column into feature set triggers rejection."""
        dirty_features = list(self.canonical_features) + ["target_aqi_overpass"]
        is_clean, leaked = verify_feature_isolation(self.df_train, dirty_features)
        self.assertFalse(is_clean)
        self.assertIn("target_aqi_overpass", leaked)

    def test_11_model_config_json_schema(self):
        """Verify configs/cp4_model_config.json contains valid configuration structure."""
        self.assertTrue(self.config_path.exists())
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["reproducibility"]["random_seed"], 42)
        self.assertEqual(cfg["target_specification"]["num_classes"], 6)
        self.assertIn("random_forest", cfg["models"])
        self.assertIn("hist_gradient_boosting", cfg["models"])
        self.assertIn("benchmark_baselines_to_beat", cfg)


if __name__ == "__main__":
    unittest.main()
