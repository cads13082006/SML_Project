"""
test_cp6e_cpcb_forecaster.py - Unit Test Suite for CPCB Next-Day Forecaster
===========================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Validates Module 2: Temporal CPCB Station Next-Day AQI Forecasting.
Includes Step 4-C Operational Leakage-Free and Calibrated Interval Audits.
"""

import unittest
import pathlib
import json
import joblib
import numpy as np

from src.models.cpcb_forecaster import (
    get_operational_bundle,
    get_retrospective_bundle,
    get_available_stations,
    predict_station_next_day,
    aqi_to_naqi_category,
    DEFAULT_BUNDLE_PATH,
    OPERATIONAL_BUNDLE_PATH,
    RETROSPECTIVE_BUNDLE_PATH,
    OPERATIONAL_METADATA_PATH
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

class TestCP6ECPCBForecaster(unittest.TestCase):
    """Test suite for CPCB Next-Day Forecasting Service."""

    def test_01_bundle_and_metadata_exist(self):
        """Verify forecaster bundles and metadata JSON exist with correct schema."""
        self.assertTrue(DEFAULT_BUNDLE_PATH.exists(), f"Default bundle missing: {DEFAULT_BUNDLE_PATH}")
        self.assertTrue(OPERATIONAL_BUNDLE_PATH.exists(), f"Operational bundle missing: {OPERATIONAL_BUNDLE_PATH}")
        self.assertTrue(RETROSPECTIVE_BUNDLE_PATH.exists(), f"Retrospective bundle missing: {RETROSPECTIVE_BUNDLE_PATH}")
        self.assertTrue(OPERATIONAL_METADATA_PATH.exists(), f"Operational metadata missing: {OPERATIONAL_METADATA_PATH}")

        with open(OPERATIONAL_METADATA_PATH, "r") as f:
            meta = json.load(f)
        self.assertEqual(meta["model_regime"], "STRICTLY_OPERATIONAL")
        self.assertEqual(meta["leakage_audit"]["causal_integrity_status"], "VERIFIED_100%_CAUSAL_ZERO_FUTURE_LEAKAGE")
        self.assertIn("calibrated_prediction_intervals", meta)

    def test_02_operational_bundle_zero_future_leakage(self):
        """Verify operational forecaster bundle strictly contains only past-available features."""
        bundle = get_operational_bundle()
        self.assertTrue(bundle.get("leakage_free_verified", False))
        features = bundle["features"]
        
        # Invariant: None of the future reanalysis features should be present
        future_features = [
            "fcst_pblh_tp1", "fcst_wind_tp1", "fcst_vent_tp1", "fcst_t2m_tp1",
            "delta_pblh", "delta_wind", "delta_vent", "vent_ratio"
        ]
        for ff in future_features:
            self.assertNotIn(ff, features, f"Future feature {ff} found in operational bundle!")

        # Past trend features should be present
        self.assertIn("delta_pblh_past", features)
        self.assertIn("delta_vent_past", features)
        self.assertIn("vent_ratio_past", features)

    def test_03_available_stations_list(self):
        """Verify get_available_stations returns exactly 38 eligible Delhi monitoring stations."""
        stations = get_available_stations()
        self.assertEqual(len(stations), 38, f"Expected 38 eligible stations, found {len(stations)}")
        station_ids = [s["station_id"] for s in stations]
        self.assertIn("CPCB_DEL_001", station_ids)
        self.assertIn("CPCB_DEL_002", station_ids) # Anand Vihar
        self.assertIn("CPCB_DEL_030", station_ids) # Punjabi Bagh

    def test_04_naqi_category_mapping(self):
        """Verify CPCB NAQI standard category mapping and color codes."""
        self.assertEqual(aqi_to_naqi_category(25)["name"], "Good")
        self.assertEqual(aqi_to_naqi_category(75)["name"], "Satisfactory")
        self.assertEqual(aqi_to_naqi_category(150)["name"], "Moderate")
        self.assertEqual(aqi_to_naqi_category(250)["name"], "Poor")
        self.assertEqual(aqi_to_naqi_category(350)["name"], "Very Poor")
        self.assertEqual(aqi_to_naqi_category(450)["name"], "Severe")
        self.assertEqual(aqi_to_naqi_category(450)["color"], "#7030A0")

    def test_05_predict_station_operational_execution(self):
        """Verify predict_station_next_day in operational mode returns complete, calibrated output."""
        res = predict_station_next_day("CPCB_DEL_002", "2023-11-05", model_mode="operational")
        self.assertEqual(res["station_id"], "CPCB_DEL_002")
        self.assertEqual(res["origin_date"], "2023-11-05")
        self.assertEqual(res["target_date"], "2023-11-06")
        self.assertTrue(res["leakage_free_verified"])
        self.assertIn("Strictly Operational", res["model_regime"])

        # Values within valid bounds
        pred_aqi = res["forecast"]["predicted_aqi"]
        self.assertGreaterEqual(pred_aqi, 0.0)
        self.assertLessEqual(pred_aqi, 500.0)
        self.assertIn(res["forecast"]["predicted_category"], ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"])

        # Calibrated intervals (Independently calibrated on October 2023 validation set)
        self.assertIn("calibrated_interval_80", res["forecast"])
        self.assertIn("calibrated_interval_90", res["forecast"])
        self.assertAlmostEqual(res["forecast"]["calibrated_margin_80"], 52.9, places=1)
        self.assertAlmostEqual(res["forecast"]["calibrated_margin_90"], 71.8, places=1)

    def test_06_retrospective_oracle_mode(self):
        """Verify retrospective oracle mode operates and uses Step 4-B upper-bound model."""
        res = predict_station_next_day("CPCB_DEL_002", "2023-11-05", model_mode="retrospective_oracle")
        self.assertFalse(res["leakage_free_verified"])
        self.assertIn("Retrospective", res["model_regime"])
        self.assertIsNotNone(res["forecast"]["predicted_aqi"])

    def test_07_persistence_baseline_comparison(self):
        """Verify persistence baseline matches current day observed AQI."""
        res = predict_station_next_day("CPCB_DEL_001", "2023-05-15")
        current_aqi = res["current_day"]["aqi"]
        pers_aqi = res["persistence_baseline"]["predicted_aqi"]
        self.assertAlmostEqual(current_aqi, pers_aqi, places=1)

    def test_08_invalid_station_handled(self):
        """Verify invalid station ID raises ValueError."""
        with self.assertRaises(ValueError):
            predict_station_next_day("CPCB_DEL_INVALID_999", "2023-11-05")

if __name__ == "__main__":
    unittest.main()
