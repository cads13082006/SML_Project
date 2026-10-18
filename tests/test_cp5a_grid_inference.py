"""
Unit tests for Checkpoint 5-A: Final Full Delhi Grid Inference Audit.
Verifies:
1. All generated metrics files, JSON reports, and figures exist and are non-empty.
2. Row count conservation: 1,137,340 grid-days, 3,116 cells x 365 days.
3. Class distribution conservation: exactly 1,137,340 for both RF and HGB.
4. Model agreement & disagreement cross-tabulation conservation.
5. Monthly temporal conservation: 12 months, 1,137,340 total grid-days.
6. Prediction confidence metrics & probability normalization integrity.
7. Audit checklist verdicts in cp5a_grid_inference_audit.json: 100% PASS.
"""

import json
from pathlib import Path
import unittest
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "cp5a_grid_inference"
DOCS_DIR = REPO_ROOT / "docs"
PRED_DIR = REPO_ROOT / "outputs" / "predictions"

EXPECTED_CELLS = 3116
EXPECTED_DAYS = 365
EXPECTED_GRID_DAYS = 1137340
AQI_CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


class TestCP5AGridInferenceAudit(unittest.TestCase):
    """Test suite for CP5-A full Delhi grid inference audit artifacts."""

    def test_01_all_cp5a_artifacts_exist_and_nonempty(self):
        """Verify existence and non-zero size of all CP5-A deliverables."""
        expected_files = [
            METRICS_DIR / "cp5a_grid_inference_audit.json",
            METRICS_DIR / "cp5a_grid_class_distribution.csv",
            METRICS_DIR / "cp5a_monthly_class_distribution.csv",
            METRICS_DIR / "cp5a_model_disagreement.csv",
            METRICS_DIR / "cp5a_prediction_confidence.csv",
            DOCS_DIR / "CP5A_GRID_INFERENCE_AUDIT.md",
            FIG_DIR / "rf_vs_hgb_annual_class_distribution.png",
            FIG_DIR / "monthly_aqi_pattern_dynamics.png",
            FIG_DIR / "rf_hgb_disagreement_heatmap.png",
            FIG_DIR / "spatial_prediction_density_map.png",
        ]
        for fpath in expected_files:
            self.assertTrue(fpath.exists(), f"File does not exist: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0, f"File is empty: {fpath}")

    def test_02_audit_checklist_all_pass(self):
        """Verify structured JSON report checklist has 15/15 PASS."""
        with open(METRICS_DIR / "cp5a_grid_inference_audit.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.assertIn("audit_checklist", data)
        checklist = data["audit_checklist"]
        self.assertEqual(len(checklist), 15, f"Expected 15 checklist items, got {len(checklist)}")
        for name, item in checklist.items():
            self.assertEqual(item.get("status"), "PASS", f"Checklist item '{name}' did not PASS: {item}")

    def test_03_annual_class_distribution_conservation(self):
        """Verify annual class distributions sum exactly to 1,137,340 for RF and HGB."""
        df = pd.read_csv(METRICS_DIR / "cp5a_grid_class_distribution.csv")
        self.assertEqual(len(df), 6)
        self.assertEqual(set(df["category"]), set(AQI_CATEGORIES))
        
        rf_total = df["rf_prediction_count"].sum()
        hgb_total = df["hgb_prediction_count"].sum()
        self.assertEqual(rf_total, EXPECTED_GRID_DAYS, f"RF total {rf_total} != {EXPECTED_GRID_DAYS}")
        self.assertEqual(hgb_total, EXPECTED_GRID_DAYS, f"HGB total {hgb_total} != {EXPECTED_GRID_DAYS}")
        
        self.assertAlmostEqual(df["rf_percentage"].sum(), 100.0, delta=0.1)
        self.assertAlmostEqual(df["hgb_percentage"].sum(), 100.0, delta=0.1)

    def test_04_model_agreement_and_disagreement_conservation(self):
        """Verify disagreement matrix sums to 1,137,340 and categorizes properly."""
        df = pd.read_csv(METRICS_DIR / "cp5a_model_disagreement.csv")
        self.assertEqual(len(df), 36)  # 6 x 6
        self.assertEqual(df["grid_day_count"].sum(), EXPECTED_GRID_DAYS)
        self.assertAlmostEqual(df["pct_of_total_grid_days"].sum(), 100.0, delta=0.01)

        # Agreement + Disagreement partition
        agreement_rows = df[df["disagreement_type"] == "AGREEMENT"]
        disagreement_rows = df[df["disagreement_type"] != "AGREEMENT"]
        self.assertEqual(agreement_rows["grid_day_count"].sum() + disagreement_rows["grid_day_count"].sum(), EXPECTED_GRID_DAYS)

        # Check adjacent boundary transitions dominate disagreements
        adjacent_count = df[df["disagreement_type"] == "ADJACENT_BOUNDARY_TRANSITION"]["grid_day_count"].sum()
        total_disagree = disagreement_rows["grid_day_count"].sum()
        self.assertGreater(adjacent_count / total_disagree, 0.90, "Adjacent disagreements should be >90% of all disagreements")

    def test_05_monthly_distribution_conservation(self):
        """Verify monthly distributions cover all 12 months with correct day counts."""
        df = pd.read_csv(METRICS_DIR / "cp5a_monthly_class_distribution.csv")
        self.assertEqual(len(df), 72)  # 12 months x 6 categories
        self.assertEqual(set(df["month"]), set(range(1, 13)))

        days_per_month = {
            1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
            7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31
        }
        for m, d in days_per_month.items():
            sub = df[df["month"] == m]
            expected_m_count = EXPECTED_CELLS * d
            self.assertEqual(sub["rf_prediction_count"].sum(), expected_m_count, f"Month {m} RF count mismatch")
            self.assertEqual(sub["hgb_prediction_count"].sum(), expected_m_count, f"Month {m} HGB count mismatch")
            self.assertAlmostEqual(sub["rf_pct_of_month"].sum(), 100.0, delta=0.2)

        self.assertEqual(df["rf_prediction_count"].sum(), EXPECTED_GRID_DAYS)

    def test_06_prediction_confidence_metrics(self):
        """Verify confidence table structure and values."""
        df = pd.read_csv(METRICS_DIR / "cp5a_prediction_confidence.csv")
        self.assertEqual(len(df), 4)  # 4 seasonal benchmark dates
        self.assertTrue((df["grid_cells_evaluated"] == EXPECTED_CELLS).all())
        self.assertTrue((df["mean_confidence"] > 0.50).all())
        self.assertTrue((df["mean_confidence"] < 1.0).all())
        self.assertTrue((df["median_confidence"] >= df["p25_confidence"]).all())
        self.assertTrue((df["p75_confidence"] >= df["median_confidence"]).all())

    def test_07_delhi_grid_prediction_parquet_integrity(self):
        """Verify the primary parquet artifact schema and contents."""
        df = pd.read_parquet(PRED_DIR / "delhi_grid_predictions_2023.parquet")
        self.assertEqual(len(df), EXPECTED_GRID_DAYS)
        self.assertEqual(df["cell_id"].nunique(), EXPECTED_CELLS)
        self.assertEqual(df["date"].nunique(), EXPECTED_DAYS)
        self.assertEqual(df.duplicated(subset=["cell_id", "date"]).sum(), 0)
        self.assertEqual(df.isna().sum().sum(), 0)
        self.assertTrue((df["prediction_type"] == "UNMONITORED_MODEL_PREDICTION").all())


if __name__ == "__main__":
    unittest.main()
