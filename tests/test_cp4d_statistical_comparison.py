"""
Unit tests for CP4-D: Formal Statistical Model Comparison & Significance Testing.

Verifies:
1. Existence and integrity of all CP4-D CSV and JSON artifacts.
2. 12-row model comparison coverage across 4 protocols and 3 models.
3. McNemar paired test conservation (n11 + n10 + n01 + n00 = 12,203) and Holm adjustment validity.
4. Paired bootstrap CI bounds (lower <= mean <= upper) and statistically significant advantages.
5. Geographic win/loss sample conservation and severe episode capture math.
6. 6-class support invariance across all evaluated configurations (344, 2069, 5232, 1800, 1893, 865).
7. Superiority of Random Forest over IDW in balanced accuracy and severe episode recall.
"""

import json
import unittest
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
DOCS_DIR = REPO_ROOT / "docs"

EXPECTED_SUPPORTS = {
    "Good": 344,
    "Satisfactory": 2069,
    "Moderate": 5232,
    "Poor": 1800,
    "Very Poor": 1893,
    "Severe": 865,
}
CANONICAL_TOTAL = 12203


class TestCP4DStatisticalComparison(unittest.TestCase):
    """Test suite for CP4-D formal statistical model comparison artifacts."""

    def test_01_cp4d_artifacts_exist_and_non_empty(self):
        """All CP4-D output artifacts and documentation must exist and be non-empty."""
        expected_files = [
            METRICS_DIR / "cp4d_model_comparison.csv",
            METRICS_DIR / "cp4d_statistical_tests.csv",
            METRICS_DIR / "cp4d_bootstrap_confidence_intervals.csv",
            METRICS_DIR / "cp4d_classwise_comparison.csv",
            METRICS_DIR / "cp4d_spatial_win_loss.csv",
            METRICS_DIR / "cp4d_model_comparison_report.json",
            DOCS_DIR / "CP4D_STATISTICAL_MODEL_COMPARISON_REPORT.md",
        ]
        for fpath in expected_files:
            self.assertTrue(fpath.exists(), f"Missing artifact: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0, f"Empty artifact: {fpath}")

    def test_02_model_comparison_coverage(self):
        """Model comparison CSV must cover 4 protocols x 3 models = 12 rows."""
        df = pd.read_csv(METRICS_DIR / "cp4d_model_comparison.csv")
        self.assertEqual(len(df), 12, f"Expected 12 rows, found {len(df)}")
        self.assertEqual(set(df["n_samples"]), {CANONICAL_TOTAL})
        expected_protocols = {
            "Protocol_A_Station_Grouped_5Fold",
            "Protocol_B_Spatial_Block",
            "Protocol_C_Buffered_5km",
            "Protocol_C_Buffered_10km",
        }
        self.assertEqual(set(df["protocol"]), expected_protocols)
        expected_models = {"Random_Forest", "HistGradientBoosting", "IDW_Spatial_Baseline"}
        self.assertEqual(set(df["model_name"]), expected_models)

    def test_03_mcnemar_paired_tests_conservation(self):
        """McNemar contingency tables must conserve total sample count (n11+n10+n01+n00 = 12203)."""
        df = pd.read_csv(METRICS_DIR / "cp4d_statistical_tests.csv")
        self.assertEqual(len(df), 12, f"Expected 12 pairwise test rows, found {len(df)}")
        for _, row in df.iterrows():
            total = (
                row["mcnemar_both_correct_n11"]
                + row["mcnemar_m1_win_n10"]
                + row["mcnemar_m2_win_n01"]
                + row["mcnemar_both_incorrect_n00"]
            )
            self.assertEqual(
                total,
                CANONICAL_TOTAL,
                f"Contingency sum mismatch for {row['protocol']} {row['model_1']} vs {row['model_2']}: {total}",
            )
            # Verify delta accuracy is consistent with discordant pair difference
            expected_delta = (row["mcnemar_m1_win_n10"] - row["mcnemar_m2_win_n01"]) / CANONICAL_TOTAL
            self.assertAlmostEqual(row["delta_accuracy"], expected_delta, places=4)
            # Verify Holm-Bonferroni monotonicity (allowing for 6-decimal rounding in CSV)
            if row["mcnemar_p_value_adj"] > 0:
                self.assertGreaterEqual(
                    row["mcnemar_p_value_adj"],
                    row["mcnemar_p_value_raw"] - 1e-6,
                    f"Adjusted p-value cannot be smaller than raw p-value",
                )

    def test_04_bootstrap_confidence_intervals_bounds(self):
        """Bootstrap CIs must satisfy lower <= mean <= upper and demonstrate RF superiority."""
        df = pd.read_csv(METRICS_DIR / "cp4d_bootstrap_confidence_intervals.csv")
        self.assertEqual(len(df), 72, f"Expected 72 bootstrap rows (4x3x6), found {len(df)}")
        for _, row in df.iterrows():
            self.assertLessEqual(
                row["ci_95_lower"],
                row["mean_difference"] + 1e-6,
                f"Lower CI bound violates mean for {row['protocol']} {row['metric_name']}",
            )
            self.assertGreaterEqual(
                row["ci_95_upper"],
                row["mean_difference"] - 1e-6,
                f"Upper CI bound violates mean for {row['protocol']} {row['metric_name']}",
            )

        # Check that for Random Forest vs IDW, Balanced Accuracy CI is strictly positive across all protocols
        rf_idw_ba = df[
            (df["model_1"] == "Random_Forest")
            & (df["model_2"] == "IDW_Spatial_Baseline")
            & (df["metric_name"] == "balanced_accuracy")
        ]
        self.assertEqual(len(rf_idw_ba), 4)
        for _, row in rf_idw_ba.iterrows():
            self.assertGreater(
                row["ci_95_lower"],
                0.05,
                f"RF Balanced Acc advantage over IDW must exceed 5% lower CI in {row['protocol']}",
            )

        # Check that for Random Forest vs IDW, Severe Recall CI is strictly positive across all protocols
        rf_idw_severe = df[
            (df["model_1"] == "Random_Forest")
            & (df["model_2"] == "IDW_Spatial_Baseline")
            & (df["metric_name"] == "severe_recall")
        ]
        self.assertEqual(len(rf_idw_severe), 4)
        for _, row in rf_idw_severe.iterrows():
            self.assertGreater(
                row["ci_95_lower"],
                0.10,
                f"RF Severe Recall advantage over IDW must exceed 10% lower CI in {row['protocol']}",
            )

    def test_05_spatial_win_loss_conservation(self):
        """Geographic block win/loss sample counts must sum exactly to overall totals."""
        df = pd.read_csv(METRICS_DIR / "cp4d_spatial_win_loss.csv")
        self.assertEqual(len(df), 6, f"Expected 6 rows (5 blocks + overall), found {len(df)}")

        blocks_df = df[df["geographic_block"] != "OVERALL_DELHI_SPATIAL_OOF"]
        overall_df = df[df["geographic_block"] == "OVERALL_DELHI_SPATIAL_OOF"].iloc[0]

        self.assertEqual(len(blocks_df), 5)
        self.assertEqual(blocks_df["block_samples"].sum(), CANONICAL_TOTAL)
        self.assertEqual(overall_df["block_samples"], CANONICAL_TOTAL)

        # Sample conservation within each block
        for _, row in df.iterrows():
            total = (
                row["rf_wins"]
                + row["idw_wins"]
                + row["both_correct"]
                + row["both_incorrect"]
            )
            self.assertEqual(total, row["block_samples"])

        # Severe samples conservation
        self.assertEqual(blocks_df["severe_samples"].sum(), EXPECTED_SUPPORTS["Severe"])
        self.assertEqual(overall_df["severe_samples"], EXPECTED_SUPPORTS["Severe"])
        self.assertEqual(blocks_df["rf_severe_caught"].sum(), overall_df["rf_severe_caught"])
        self.assertEqual(blocks_df["idw_severe_caught"].sum(), overall_df["idw_severe_caught"])

        # RF caught 686 Severe vs IDW 520 (+166 episodes)
        self.assertEqual(overall_df["rf_severe_caught"], 686)
        self.assertEqual(overall_df["idw_severe_caught"], 520)

    def test_06_classwise_metrics_support_integrity(self):
        """Classwise supports must be invariant across all protocols and models."""
        df = pd.read_csv(METRICS_DIR / "cp4d_classwise_comparison.csv")
        self.assertEqual(len(df), 72, f"Expected 72 classwise rows (4x3x6), found {len(df)}")

        for category, expected_count in EXPECTED_SUPPORTS.items():
            sub = df[df["category"] == category]
            self.assertEqual(len(sub), 12, f"Expected 12 evaluations for {category}")
            self.assertTrue(
                (sub["support"] == expected_count).all(),
                f"Support mismatch for {category}: expected {expected_count}, got {set(sub['support'])}",
            )

    def test_07_rf_vs_idw_balanced_and_severe_superiority(self):
        """Random Forest must strictly exceed IDW on Balanced Accuracy and Severe Recall across all protocols."""
        df = pd.read_csv(METRICS_DIR / "cp4d_model_comparison.csv")
        for protocol in df["protocol"].unique():
            rf_row = df[(df["protocol"] == protocol) & (df["model_name"] == "Random_Forest")].iloc[0]
            idw_row = df[(df["protocol"] == protocol) & (df["model_name"] == "IDW_Spatial_Baseline")].iloc[0]

            self.assertGreater(
                rf_row["balanced_accuracy"],
                idw_row["balanced_accuracy"],
                f"RF balanced accuracy did not exceed IDW in {protocol}",
            )
            self.assertGreater(
                rf_row["severe_recall"],
                idw_row["severe_recall"],
                f"RF severe recall did not exceed IDW in {protocol}",
            )

    def test_08_json_report_schema(self):
        """JSON summary report must be valid and contain all required sections."""
        json_path = METRICS_DIR / "cp4d_model_comparison_report.json"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        required_keys = [
            "milestone",
            "timestamp",
            "n_samples",
            "protocols_evaluated",
            "bootstrap_iterations",
            "statistical_tests_summary",
            "scientific_limitations",
        ]
        for key in required_keys:
            self.assertIn(key, data, f"Missing key in JSON report: {key}")

        self.assertEqual(data["n_samples"], CANONICAL_TOTAL)
        self.assertEqual(len(data["protocols_evaluated"]), 4)


if __name__ == "__main__":
    unittest.main()
