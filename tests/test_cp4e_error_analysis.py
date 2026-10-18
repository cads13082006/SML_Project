"""
Unit tests for CP4-E: Model Error Analysis & Feature Importance.

Verifies:
1. Existence and integrity of all CP4-E CSV artifacts, JSON report, markdown documentation, and figures.
2. Exact One-vs-Rest confusion math: TP + FN = support, TP + FP + FN + TN = 12,203 for all classes.
3. 6-class support conservation: Good=344, Satisfactory=2069, Moderate=5232, Poor=1800, Very Poor=1893, Severe=865.
4. Severe episode dataset integrity: all 865 ground Severe cases classified as TP or FN.
5. Seasonal sample conservation: Winter(3121) + Pre-Monsoon(3099) + Monsoon(3850) + Post-Monsoon(2133) = 12,203.
6. Permutation importance covers all 46 canonical features evaluated on test folds.
7. Meteorological regime consistency across physical threshold brackets.
"""

import json
import unittest
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
DOCS_DIR = REPO_ROOT / "docs"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
CONF_DIR = FIGURES_DIR / "cp4e_confusion_matrices"
ERR_DIR = FIGURES_DIR / "cp4e_error_analysis"

CANONICAL_TOTAL = 12203
EXPECTED_SUPPORTS = {
    "Good": 344,
    "Satisfactory": 2069,
    "Moderate": 5232,
    "Poor": 1800,
    "Very Poor": 1893,
    "Severe": 865,
}
SEASON_SAMPLES = {
    "Monsoon": 3709,
    "Pre_Monsoon": 3267,
    "Winter": 3159,
    "Post_Monsoon": 2068,
}


class TestCP4EErrorAnalysis(unittest.TestCase):
    """Test suite for CP4-E error analysis and feature importance deliverables."""

    def test_01_cp4e_artifacts_exist_and_non_empty(self):
        """All CP4-E metrics CSVs, JSON, documentation, and figures must exist and be non-empty."""
        expected_files = [
            METRICS_DIR / "cp4e_classwise_error_metrics.csv",
            METRICS_DIR / "cp4e_severe_error_analysis.csv",
            METRICS_DIR / "cp4e_seasonal_error_analysis.csv",
            METRICS_DIR / "cp4e_meteorological_error_analysis.csv",
            METRICS_DIR / "cp4e_permutation_importance.csv",
            METRICS_DIR / "cp4e_error_analysis_report.json",
            DOCS_DIR / "CP4E_ERROR_ANALYSIS_REPORT.md",
            CONF_DIR / "rf_station_grouped_confusion_matrix.png",
            CONF_DIR / "rf_spatial_block_confusion_matrix.png",
            ERR_DIR / "severe_recall_by_season.png",
            ERR_DIR / "severe_recall_by_pblh_regime.png",
            ERR_DIR / "oof_feature_importance_ranking.png",
        ]
        for fpath in expected_files:
            self.assertTrue(fpath.exists(), f"Missing artifact: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0, f"Empty artifact: {fpath}")

    def test_02_classwise_one_vs_rest_math_conservation(self):
        """TP + FN must equal ground support; TP + FP + FN + TN must equal 12,203."""
        df = pd.read_csv(METRICS_DIR / "cp4e_classwise_error_metrics.csv")
        self.assertEqual(len(df), 12)  # 2 protocols x 6 classes
        for _, row in df.iterrows():
            support = row["support"]
            self.assertEqual(row["tp"] + row["fn"], support)
            self.assertEqual(
                row["tp"] + row["fp"] + row["fn"] + row["tn"],
                CANONICAL_TOTAL,
                f"OVR sum mismatch for {row['protocol']} {row['category']}",
            )
            # Verify class support matches canonical baseline
            expected_sup = EXPECTED_SUPPORTS[row["category"]]
            self.assertEqual(support, expected_sup)

    def test_03_severe_episode_analysis_integrity(self):
        """Severe episode dataset must account for all 865 ground Severe cases per protocol."""
        df = pd.read_csv(METRICS_DIR / "cp4e_severe_error_analysis.csv")
        self.assertGreater(len(df), 0)

        for protocol in ["Protocol_A_Station_Grouped_5Fold", "Protocol_B_Spatial_Block"]:
            sub = df[df["protocol"] == protocol]
            true_severe = sub[sub["target_aqi_overpass_category"] == "Severe"]
            self.assertEqual(
                len(true_severe),
                EXPECTED_SUPPORTS["Severe"],
                f"Severe ground count mismatch in {protocol}: expected {EXPECTED_SUPPORTS['Severe']}, got {len(true_severe)}",
            )
            tp_count = (true_severe["classification_outcome"] == "TRUE_POSITIVE").sum()
            fn_count = (true_severe["classification_outcome"] == "FALSE_NEGATIVE").sum()
            self.assertEqual(tp_count + fn_count, EXPECTED_SUPPORTS["Severe"])

            # In Protocol B: RF caught 686 Severe, missed 179
            if protocol == "Protocol_B_Spatial_Block":
                self.assertEqual(tp_count, 686)
                self.assertEqual(fn_count, 179)

    def test_04_seasonal_sample_conservation(self):
        """Seasonal sample counts must partition 12,203 samples exactly."""
        df = pd.read_csv(METRICS_DIR / "cp4e_seasonal_error_analysis.csv")
        self.assertEqual(len(df), 8)  # 2 protocols x 4 seasons

        for protocol in df["protocol"].unique():
            sub = df[df["protocol"] == protocol]
            self.assertEqual(sub["sample_count"].sum(), CANONICAL_TOTAL)
            for season, expected_count in SEASON_SAMPLES.items():
                s_row = sub[sub["season"] == season].iloc[0]
                self.assertEqual(
                    s_row["sample_count"],
                    expected_count,
                    f"Sample count mismatch for {protocol} {season}",
                )
            # Severe episodes sum across seasons must equal 865
            self.assertEqual(sub["severe_support"].sum(), EXPECTED_SUPPORTS["Severe"])

    def test_05_permutation_importance_coverage(self):
        """Permutation importance must evaluate all 46 canonical features."""
        df = pd.read_csv(METRICS_DIR / "cp4e_permutation_importance.csv")
        self.assertEqual(len(df), 46, f"Expected 46 canonical features, got {len(df)}")
        self.assertEqual(df["rank_oof_macro_f1"].min(), 1)
        self.assertEqual(df["rank_oof_macro_f1"].max(), 46)
        # Verify Gini importance sums approximately to 1.0
        self.assertAlmostEqual(df["gini_importance"].sum(), 1.0, places=2)

    def test_06_meteorological_regimes_coverage(self):
        """Meteorological regime table must cover PBLH, Ventilation, Wind, and AOD regimes."""
        df = pd.read_csv(METRICS_DIR / "cp4e_meteorological_error_analysis.csv")
        expected_variables = {
            "PBLH_Daily_Mean_Inversion",
            "PBLH_Overpass_Convection",
            "Ventilation_Index",
            "Wind_Speed",
            "MODIS_AOD",
        }
        self.assertEqual(set(df["variable_name"]), expected_variables)
        for var_name in expected_variables:
            sub = df[df["variable_name"] == var_name]
            if var_name == "MODIS_AOD":
                # MODIS has 7,153 observed samples due to orbital/cloud screening
                self.assertEqual(sub["sample_count"].sum(), 7153)
            else:
                self.assertEqual(sub["sample_count"].sum(), CANONICAL_TOTAL)
                self.assertEqual(sub["severe_support"].sum(), EXPECTED_SUPPORTS["Severe"])

    def test_07_error_analysis_json_schema(self):
        """JSON summary report must be valid and contain required diagnostic sections."""
        json_path = METRICS_DIR / "cp4e_error_analysis_report.json"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        required_keys = [
            "milestone",
            "timestamp",
            "total_ground_samples",
            "key_findings",
            "scientific_conclusions",
        ]
        for key in required_keys:
            self.assertIn(key, data, f"Missing key in JSON report: {key}")

        self.assertEqual(data["total_ground_samples"], CANONICAL_TOTAL)
        self.assertIn("confusion_transitions_spatial", data["key_findings"])
        self.assertIn("seasonal_performance_spatial", data["key_findings"])
        self.assertIn("pblh_inversion_impact", data["key_findings"])
        self.assertIn("top_5_permutation_predictors", data["key_findings"])


if __name__ == "__main__":
    unittest.main()
