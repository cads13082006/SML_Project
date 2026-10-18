"""
Unit tests for Step 9C UI Simplification & Map Data Preparation Integrity.
Verifies that:
1. Navigation contains strictly 5 pages (removing Model Performance and Feature Importance).
2. Delhi authentic boundary has 880 vertices and correct coordinate bounding.
3. Master grid geometry contains 3,116 cells (1,897 NCT interior/boundary + 1,219 NCR buffer).
4. Verified metrics for RF (65.47%), HGB (65.33%), and Option A (69.01%) are consistent.
5. Option A live inference pipeline for individual cells executes correctly.
"""

import json
import pathlib
import unittest
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestStep9CUISimplification(unittest.TestCase):

    def test_navigation_pages_strictly_five(self):
        """Verify that visible navigation contains exactly 5 pages and removed pages are absent."""
        app_file = REPO_ROOT / "app" / "streamlit_app.py"
        self.assertTrue(app_file.exists(), "streamlit_app.py must exist")

        with open(app_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Check PAGES list definition
        self.assertIn('"🏛️ Home / Overview"', content)
        self.assertIn('"🗺️ Delhi Pollution Map"', content)
        self.assertIn('"🔮 Interactive Grid Prediction"', content)
        self.assertIn('"📈 Next-Day AQI Forecast"', content)
        self.assertIn('"📡 Ground Observations / Data Explorer"', content)

        # Removed pages should NOT be in PAGES list
        start_pages = content.find("PAGES = [")
        end_pages = content.find("]", start_pages)
        pages_def = content[start_pages:end_pages]

        self.assertNotIn("Model Performance", pages_def)
        self.assertNotIn("Feature Importance & Methodology", pages_def)

    def test_delhi_boundary_geometry(self):
        """Verify authentic 880-vertex Delhi NCT boundary file."""
        b_file = REPO_ROOT / "data" / "raw" / "delhi_boundary" / "delhi_nct_boundary.geojson"
        self.assertTrue(b_file.exists(), "Authentic Delhi boundary GeoJSON must exist")

        with open(b_file, "r", encoding="utf-8") as f:
            d = json.load(f)

        coords = d["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual(len(coords), 880, "Delhi NCT boundary must have exactly 880 vertices")

        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        self.assertAlmostEqual(min(lons), 76.8388, places=3)
        self.assertAlmostEqual(max(lons), 77.3453, places=3)
        self.assertAlmostEqual(min(lats), 28.4046, places=3)
        self.assertAlmostEqual(max(lats), 28.8834, places=3)

    def test_master_grid_geometry_counts(self):
        """Verify master grid geometry cell counts (3,116 total = 1,897 NCT + 1,219 buffer)."""
        geom_file = REPO_ROOT / "data" / "processed" / "master_grid_geometry.parquet"
        self.assertTrue(geom_file.exists(), "master_grid_geometry.parquet must exist")

        df = pd.read_parquet(geom_file)
        self.assertEqual(len(df), 3116, "Master grid must have exactly 3,116 cells")

        nct_cells = df[df["is_intersecting_nct"] == True]
        self.assertEqual(len(nct_cells), 1897, "Delhi NCT interior/intersecting must have 1,897 cells")

        buffer_cells = df[df["is_intersecting_nct"] == False]
        self.assertEqual(len(buffer_cells), 1219, "Regional buffer must have 1,219 cells")

    def test_verified_model_metrics_consistency(self):
        """Verify that baseline RF, HGB, and Option A production metrics match verified source of truth."""
        rf_file = REPO_ROOT / "outputs" / "models" / "rf_station_grouped_metrics.json"
        hgb_file = REPO_ROOT / "outputs" / "models" / "hgb_station_grouped_metrics.json"
        optA_file = REPO_ROOT / "outputs" / "models" / "optionA_production_metadata.json"

        with open(rf_file, "r") as f:
            rf_m = json.load(f)["overall_oof_metrics"]
        with open(hgb_file, "r") as f:
            hgb_m = json.load(f)["overall_oof_metrics"]
        with open(optA_file, "r") as f:
            optA_m = json.load(f)["validated_cross_validation_metrics"]

        # RF baseline: 65.47%
        self.assertAlmostEqual(rf_m["accuracy"] * 100, 65.4675, places=2)
        # HGB baseline: 65.33%
        self.assertAlmostEqual(hgb_m["accuracy"] * 100, 65.3282, places=2)
        # Option A champion: 69.01%
        self.assertAlmostEqual(optA_m["accuracy"] * 100, 69.0076, places=2)
        self.assertAlmostEqual(optA_m["severe_recall"] * 100, 83.6994, places=2)

    def test_option_a_single_cell_inference(self):
        """Verify Option A live inference for a canonical cell on peak smog date."""
        from src.models.grid_predictor import predict_cell_day

        res = predict_cell_day("DELHI_SIN_R0162_C0942", "2023-11-05", model_choice="optionA")
        self.assertIn("prediction", res)
        self.assertEqual(res["prediction"]["predicted_category"], "Severe")
        self.assertGreater(res["prediction"]["probabilities"]["Severe"], 0.30)
        self.assertTrue(res["is_monitored_cell"])
        self.assertIn("environmental_telemetry", res)


if __name__ == "__main__":
    unittest.main()
