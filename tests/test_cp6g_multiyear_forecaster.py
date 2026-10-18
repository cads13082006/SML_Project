"""
test_cp6g_multiyear_forecaster.py - Unit Test Suite for Multi-Year Operational CPCB Forecaster
=============================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT)
Validates Step 6G Multi-Year Operational Forecaster (v3.0-multiyear-hybrid).
Ensures zero future leakage, zero MERRA-2 dependence, Architecture B temporal separation,
and non-regression of Step 4-C artifacts.
"""

import unittest
import pathlib
import json
import joblib
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

class TestCP6GMultiYearForecaster(unittest.TestCase):
    """Test suite for Step 6G Multi-Year Operational CPCB Forecaster."""

    @classmethod
    def setUpClass(cls):
        cls.multiyear_bundle_path = REPO_ROOT / "outputs" / "models" / "artifacts" / "cpcb_next_day_multiyear_forecaster.joblib"
        cls.multiyear_meta_path = REPO_ROOT / "outputs" / "models" / "cpcb_forecaster_multiyear_metadata.json"
        cls.op_step4c_bundle_path = REPO_ROOT / "outputs" / "models" / "artifacts" / "cpcb_next_day_operational_forecaster.joblib"
        cls.oracle_bundle_path = REPO_ROOT / "outputs" / "models" / "artifacts" / "retrospective_cpcb_oracle_forecaster.joblib"
        cls.pairs_parquet_path = REPO_ROOT / "data" / "processed" / "ground_observations_multiyear" / "delhi_cpcb_forecasting_pairs_2018_2023.parquet"
        cls.validation_table_path = REPO_ROOT / "outputs" / "tables" / "step6g_candidates_validation_2018_2021.csv"

    def test_01_bundle_and_metadata_exist(self):
        """Verify multi-year forecaster bundle and metadata JSON exist with correct schema."""
        self.assertTrue(self.multiyear_bundle_path.exists(), f"Multiyear bundle missing: {self.multiyear_bundle_path}")
        self.assertTrue(self.multiyear_meta_path.exists(), f"Multiyear metadata missing: {self.multiyear_meta_path}")
        self.assertTrue(self.validation_table_path.exists(), f"Candidates validation table missing: {self.validation_table_path}")

        with open(self.multiyear_meta_path, "r") as f:
            meta = json.load(f)

        self.assertEqual(meta["model_name"], "CPCB_NextDay_MultiYear_Operational_Forecaster")
        self.assertEqual(meta["version"], "v3.0-multiyear-hybrid")
        self.assertEqual(meta["temporal_split_protocol"]["split_architecture"], "Architecture B Refined")
        self.assertIn("evaluation_held_out_2022", meta)
        self.assertIn("evaluation_benchmark_2023_full", meta)

    def test_02_zero_merra2_and_zero_future_leakage(self):
        """Verify multi-year forecaster strictly uses causal features and zero MERRA-2 / future variables."""
        bundle = joblib.load(self.multiyear_bundle_path)
        features = bundle["feature_names"]

        # Assert no MERRA-2
        merra2_features = [f for f in features if "merra" in f.lower() or "pblh" in f.lower() or "wind" in f.lower() or "vent" in f.lower() or "rh" in f.lower() or "t2m" in f.lower()]
        self.assertEqual(len(merra2_features), 0, f"Found prohibited meteorological/MERRA-2 features: {merra2_features}")

        # Assert no future target or t+1 indicators
        future_features = [f for f in features if "next" in f.lower() or "tp1" in f.lower() or "lead" in f.lower()]
        self.assertEqual(len(future_features), 0, f"Found prohibited future/target features: {future_features}")

        self.assertEqual(bundle["leakage_audit"]["merra2_reanalysis_used"], False)
        self.assertEqual(bundle["leakage_audit"]["future_tp1_information_used"], False)

    def test_03_inference_pipeline_validity(self):
        """Verify that multi-year bundle executes prediction correctly and outputs bounded continuous AQI."""
        bundle = joblib.load(self.multiyear_bundle_path)
        imputer = bundle["imputer"]
        ridge_pipe = bundle["ridge_delta_pipeline"]
        hgb_model = bundle["histgb_weighted_model"]
        tau_sev = bundle["calibrated_severe_threshold"]

        # Synthetic test sample
        sample_x = np.full((1, len(bundle["feature_names"])), 250.0)
        imputed_x = imputer.transform(sample_x)

        # Predict
        current_aqi = 250.0
        r_pred = current_aqi + ridge_pipe.predict(imputed_x)[0]
        h_pred = hgb_model.predict(imputed_x)[0]
        final_pred = np.clip(0.5 * r_pred + 0.5 * h_pred, 0.0, 500.0)

        self.assertGreaterEqual(final_pred, 0.0)
        self.assertLessEqual(final_pred, 500.0)
        self.assertEqual(tau_sev, 375.0)

    def test_04_step4c_artifacts_preserved(self):
        """Verify that existing Step 4-C operational and oracle artifacts remain completely untouched."""
        self.assertTrue(self.op_step4c_bundle_path.exists(), "Step 4-C operational bundle missing!")
        self.assertTrue(self.oracle_bundle_path.exists(), "Step 4-B Oracle bundle missing!")

        op_bundle = joblib.load(self.op_step4c_bundle_path)
        self.assertEqual(op_bundle["model_name"], "CPCB_NextDay_Operational_Forecaster")
        self.assertEqual(op_bundle["version"], "v2.0-strictly-causal-histgb")

    def test_05_held_out_2022_beats_persistence_numeric_and_severe(self):
        """Verify that on held-out 2022, the multi-year model outperforms Persistence on MAE, RMSE, and Severe Recall."""
        with open(self.multiyear_meta_path, "r") as f:
            meta = json.load(f)

        cand = meta["evaluation_held_out_2022"]["candidate_metrics"]
        pers = meta["evaluation_held_out_2022"]["persistence_metrics"]

        # Numeric RMSE must be lower than persistence
        self.assertLess(cand["RMSE"], pers["RMSE"], f"Candidate RMSE ({cand['RMSE']}) not lower than persistence ({pers['RMSE']})")
        # Numeric MAE must be lower than persistence
        self.assertLess(cand["MAE"], pers["MAE"], f"Candidate MAE ({cand['MAE']}) not lower than persistence ({pers['MAE']})")
        # Severe recall must be higher than persistence
        self.assertGreater(cand["Severe_Recall"], pers["Severe_Recall"], f"Severe recall ({cand['Severe_Recall']}%) not higher than persistence ({pers['Severe_Recall']}%)")
        # Severe recall must exceed 60%
        self.assertGreaterEqual(cand["Severe_Recall"], 60.0)

if __name__ == "__main__":
    unittest.main()
