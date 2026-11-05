"""
Unit tests for Checkpoint 5-B: Final Scientific Results, Maps & Submission Artifacts.
Verifies:
1. Existence and non-empty status of all 11 manuscript CSV tables.
2. Existence and non-empty status of all 10 publication maps in outputs/figures/cp5b_final_maps/.
3. Structural completeness of docs/FINAL_SCIENTIFIC_REPORT.md (all 23 required sections).
4. Structural completeness of docs/FINAL_REPRODUCIBILITY_GUIDE.md.
5. Numerical parity across tables with canonical source metrics.
6. Git HEAD baseline integrity check (0e66e00dfcd616424531b7d54e8dfb914dfc60eb).
"""

from pathlib import Path
import subprocess
import unittest
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
MAPS_DIR = REPO_ROOT / "outputs" / "figures" / "cp5b_final_maps"
DOCS_DIR = REPO_ROOT / "docs"

EXPECTED_SECTIONS = [
    "1. Abstract",
    "2. Introduction and Problem Statement",
    "3. Research Objectives",
    "4. Study Area",
    "5. Data Sources and Provenance",
    "6. Dataset Acquisition and Quality Assurance",
    "7. Ground-Label Construction",
    "8. Spatial Grid and Temporal Design",
    "9. Feature Engineering",
    "10. Leakage-Safe Evaluation Design",
    "11. Models and Baseline",
    "12. Statistical Comparison and Hypothesis Testing",
    "13. Results and Canonical Metrics",
    "14. Confusion Matrices and Classwise Metrics",
    "15. Error Analysis and Diagnostic Audits",
    "16. Seasonal Analysis",
    "17. Meteorological Regime Analysis",
    "18. Full-Grid 2023 Predictions",
    "19. Spatial Maps and Cartographic Interpretation",
    "20. Scientific Limitations and Methodological Guardrails",
    "21. Reproducibility and Audit Verification",
    "22. Conclusion",
    "23. References with Verified Citations"
]


class TestCP5BFinalSubmission(unittest.TestCase):
    """Test suite for CP5-B final deliverables and scientific reconciliation."""

    def test_01_all_11_manuscript_tables_exist(self):
        """Verify that all 11 CSV tables exist in outputs/tables/ and are non-empty."""
        expected_tables = [
            "table1_dataset_inventory.csv",
            "table2_class_support_distribution.csv",
            "table3_station_grouped_evaluation.csv",
            "table4_spatial_and_buffered_evaluation.csv",
            "table5_statistical_comparisons.csv",
            "table6_classwise_error_metrics.csv",
            "table7_seasonal_error_metrics.csv",
            "table8_feature_importance.csv",
            "table9_full_grid_predicted_distribution.csv",
            "table10_model_disagreement_and_confidence.csv",
            "figure_inventory.csv"
        ]
        for tname in expected_tables:
            tpath = TABLES_DIR / tname
            self.assertTrue(tpath.exists(), f"Missing table: {tname}")
            self.assertGreater(tpath.stat().st_size, 0, f"Empty table: {tname}")

    def test_02_all_10_publication_maps_exist(self):
        """Verify that all 10 final maps exist in outputs/figures/cp5b_final_maps/."""
        expected_maps = [
            "01_annual_rf_predicted_aqi_category_distribution.png",
            "02_annual_hgb_predicted_aqi_category_distribution.png",
            "03_representative_winter_spatial_prediction.png",
            "04_representative_pre_monsoon_spatial_prediction.png",
            "05_representative_monsoon_spatial_prediction.png",
            "06_representative_post_monsoon_spatial_prediction.png",
            "07_rf_hgb_spatial_disagreement.png",
            "08_prediction_confidence_distribution.png",
            "09_station_distribution_and_coverage.png",
            "10_spatial_block_and_buffer_geometry.png"
        ]
        for mname in expected_maps:
            mpath = MAPS_DIR / mname
            self.assertTrue(mpath.exists(), f"Missing map: {mname}")
            self.assertGreater(mpath.stat().st_size, 50000, f"Map image too small: {mname}")

    def test_03_final_scientific_report_completeness(self):
        """Verify that docs/FINAL_SCIENTIFIC_REPORT.md exists and contains all 23 sections."""
        rep_path = DOCS_DIR / "FINAL_SCIENTIFIC_REPORT.md"
        self.assertTrue(rep_path.exists(), "Missing FINAL_SCIENTIFIC_REPORT.md")
        self.assertGreater(rep_path.stat().st_size, 15000, "Report file is too short")
        
        with open(rep_path, "r", encoding="utf-8") as f:
            content = f.read()

        for sec in EXPECTED_SECTIONS:
            self.assertIn(sec, content, f"Report is missing required section: {sec}")

    def test_04_final_reproducibility_guide_completeness(self):
        """Verify that docs/FINAL_REPRODUCIBILITY_GUIDE.md exists and is non-empty."""
        guide_path = DOCS_DIR / "FINAL_REPRODUCIBILITY_GUIDE.md"
        self.assertTrue(guide_path.exists(), "Missing FINAL_REPRODUCIBILITY_GUIDE.md")
        self.assertGreater(guide_path.stat().st_size, 2000, "Reproducibility guide is too short")

    def test_05_table2_numerical_parity(self):
        """Verify Table 2 class support sums and counts match canonical datasets."""
        df = pd.read_csv(TABLES_DIR / "table2_class_support_distribution.csv")
        self.assertEqual(len(df), 7)  # 6 classes + Total row
        tot_row = df[df["aqi_category"] == "Total"].iloc[0]
        self.assertEqual(tot_row["ground_support_n"], 12203)
        self.assertEqual(tot_row["grid_rf_predictions_n"], 1137340)
        self.assertEqual(tot_row["grid_hgb_predictions_n"], 1137340)

        # Check severe ground support is canonical 865
        sev_row = df[df["aqi_category"] == "Severe"].iloc[0]
        self.assertEqual(sev_row["ground_support_n"], 865)

    def test_06_table3_station_grouped_parity(self):
        """Verify Table 3 metrics match audited CP4-B/CP4-D results."""
        df = pd.read_csv(TABLES_DIR / "table3_station_grouped_evaluation.csv")
        rf_row = df[df["model_name"] == "Random Forest"].iloc[0]
        idw_row = df[df["model_name"] == "IDW Spatial Baseline"].iloc[0]

        self.assertAlmostEqual(rf_row["balanced_accuracy_pct"], 62.91, delta=0.05)
        self.assertAlmostEqual(rf_row["severe_recall_pct"], 78.50, delta=0.05)
        self.assertAlmostEqual(idw_row["balanced_accuracy_pct"], 54.79, delta=0.05)
        self.assertAlmostEqual(idw_row["severe_recall_pct"], 60.12, delta=0.05)

    def test_07_table4_spatial_and_buffered_aggregations(self):
        """Verify Table 4 reports both Block Macro and Global Pooled metrics."""
        df = pd.read_csv(TABLES_DIR / "table4_spatial_and_buffered_evaluation.csv")
        aggregations = set(df["aggregation"])
        self.assertTrue(any("Block Macro" in a for a in aggregations))
        self.assertTrue(any("Global Micro-Pooled" in a for a in aggregations))

    def test_08_table5_bootstrap_confidence_intervals(self):
        """Verify Table 5 bootstrap metrics match audited CP4-D intervals."""
        df = pd.read_csv(TABLES_DIR / "table5_statistical_comparisons.csv")
        sub = df[(df["comparison_pair"] == "Random Forest vs IDW Baseline") & 
                 (df["target_metric"] == "Balanced Accuracy") &
                 (df["evaluation_protocol"].str.contains("Protocol A"))]
        self.assertEqual(len(sub), 1)
        row = sub.iloc[0]
        self.assertEqual(row["mean_difference"], "+8.17%")
        self.assertEqual(row["ci_95_lower"], "+6.61%")
        self.assertEqual(row["ci_95_upper"], "+9.94%")
        self.assertEqual(row["p_value"], "< 0.001")

    def test_09_git_head_integrity(self):
        """Verify Git lineage ancestry strictly traces back to frozen baseline CP3-G."""
        res_find = subprocess.run(["git", "log", "--grep=CP3-G: freeze leakage-safe pre-ML feature datasets", "-1", "--format=%H"], capture_output=True, text=True)
        baseline_sha = res_find.stdout.strip() or "a574ba31ef4d05bb6e3a7cbbb08fada71afae0d0"
        res = subprocess.run(["git", "merge-base", "--is-ancestor", baseline_sha, "HEAD"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Git lineage broken: {baseline_sha} is not an ancestor of HEAD")
        res_msg = subprocess.run(["git", "log", "-1", "--format=%s", baseline_sha], capture_output=True, text=True, check=True)
        self.assertEqual(res_msg.stdout.strip(), "CP3-G: freeze leakage-safe pre-ML feature datasets")


if __name__ == "__main__":
    unittest.main()
