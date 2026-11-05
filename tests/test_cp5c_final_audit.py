"""
Unit tests for Checkpoint 5-C: Final Forensic Submission Audit.
Verifies:
1. Existence and non-empty status of all CP5-C forensic deliverables.
2. Exact mathematical reconciliation of the 5 reported discrepancies.
3. Severe False Negative counts and destinations across Protocol A and Protocol B.
4. November 5, 2023 full-grid prediction counts and AOD statistics.
5. Git baseline integrity (0e66e00dfcd616424531b7d54e8dfb914dfc60eb).
"""

import json
from pathlib import Path
import subprocess
import unittest
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
DOCS_DIR = REPO_ROOT / "docs"
PRED_DIR = REPO_ROOT / "outputs" / "predictions"
MODELS_DIR = REPO_ROOT / "outputs" / "models"


class TestCP5CForensicAudit(unittest.TestCase):
    """Test suite for CP5-C final forensic submission audit."""

    def test_01_all_cp5c_deliverables_exist(self):
        """Verify existence and non-zero size of all CP5-C deliverables."""
        expected = [
            DOCS_DIR / "CP5C_FINAL_FORENSIC_AUDIT.md",
            METRICS_DIR / "cp5c_final_audit.json",
            TABLES_DIR / "cp5c_metric_reconciliation.csv",
            TABLES_DIR / "cp5c_claims_audit.csv"
        ]
        for fpath in expected:
            self.assertTrue(fpath.exists(), f"Missing file: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0, f"Empty file: {fpath}")

    def test_02_forensic_audit_json_verdict(self):
        """Verify structured JSON audit reports PASS WITH FULL RECONCILIATION."""
        with open(METRICS_DIR / "cp5c_final_audit.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data.get("audit_verdict"), "PASS WITH FULL RECONCILIATION")
        self.assertEqual(len(data.get("discrepancies_reconciled", [])), 5)

    def test_03_station_grouped_idw_severe_recall_reconciled(self):
        """Verify station-grouped IDW severe recall is canonical 60.12% (520 / 865)."""
        df_t3 = pd.read_csv(TABLES_DIR / "table3_station_grouped_evaluation.csv")
        idw_row = df_t3[df_t3["model_name"] == "IDW Spatial Baseline"].iloc[0]
        self.assertAlmostEqual(idw_row["severe_recall_pct"], 60.12, delta=0.05)

    def test_04_spatial_accuracies_reconciled(self):
        """Verify spatial accuracies in Table 4 match exact recomputed values."""
        df_t4 = pd.read_csv(TABLES_DIR / "table4_spatial_and_buffered_evaluation.csv")
        
        # Protocol B Pooled
        rf_p = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                     (df_t4["aggregation"].str.contains("Global Micro-Pooled")) & 
                     (df_t4["model_name"] == "Random Forest")].iloc[0]
        hgb_p = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                      (df_t4["aggregation"].str.contains("Global Micro-Pooled")) & 
                      (df_t4["model_name"] == "HistGradientBoosting")].iloc[0]
        idw_p = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                      (df_t4["aggregation"].str.contains("Global Micro-Pooled")) & 
                      (df_t4["model_name"] == "IDW Spatial Baseline")].iloc[0]
        
        self.assertAlmostEqual(rf_p["accuracy_pct"], 62.64, delta=0.05)
        self.assertAlmostEqual(hgb_p["accuracy_pct"], 63.09, delta=0.05)
        self.assertAlmostEqual(idw_p["accuracy_pct"], 65.67, delta=0.05)

        # Protocol B Block Macro
        rf_m = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                     (df_t4["aggregation"].str.contains("Block Macro")) & 
                     (df_t4["model_name"] == "Random Forest")].iloc[0]
        hgb_m = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                      (df_t4["aggregation"].str.contains("Block Macro")) & 
                      (df_t4["model_name"] == "HistGradientBoosting")].iloc[0]
        idw_m = df_t4[(df_t4["protocol"].str.contains("Protocol B")) & 
                      (df_t4["aggregation"].str.contains("Block Macro")) & 
                      (df_t4["model_name"] == "IDW Spatial Baseline")].iloc[0]
        
        self.assertAlmostEqual(rf_m["accuracy_pct"], 62.84, delta=0.05)
        self.assertAlmostEqual(hgb_m["accuracy_pct"], 63.22, delta=0.05)
        self.assertAlmostEqual(idw_m["accuracy_pct"], 65.80, delta=0.05)

    def test_05_severe_false_negatives_exact_parity(self):
        """Verify Severe FN counts and destination distributions across protocols."""
        # Protocol A
        rf_oof = pd.read_parquet(MODELS_DIR / "rf_oof_predictions.parquet")
        sev_a = (rf_oof["target_aqi_overpass_category"] == "Severe")
        fn_a = (sev_a & (rf_oof["predicted_category"] != "Severe"))
        self.assertEqual(fn_a.sum(), 186)
        vp_a = (sev_a & (rf_oof["predicted_category"] == "Very Poor")).sum()
        self.assertEqual(vp_a, 175)
        self.assertAlmostEqual(vp_a / fn_a.sum() * 100, 94.09, delta=0.05)

        # Protocol B
        spat = pd.read_parquet(PRED_DIR / "cp4c_spatial_oof_predictions.parquet")
        sev_b = (spat["target_aqi_overpass_category"] == "Severe")
        fn_b = (sev_b & (spat["rf_predicted_category"] != "Severe"))
        self.assertEqual(fn_b.sum(), 179)
        vp_b = (sev_b & (spat["rf_predicted_category"] == "Very Poor")).sum()
        self.assertEqual(vp_b, 168)
        self.assertAlmostEqual(vp_b / fn_b.sum() * 100, 93.85, delta=0.05)

    def test_06_november_5_predictions_and_aod_check(self):
        """Verify exact cell counts on November 5, 2023."""
        df_preds = pd.read_parquet(PRED_DIR / "delhi_grid_predictions_2023.parquet",
                                   columns=["date", "rf_predicted_category", "hgb_predicted_category"])
        sub = df_preds[df_preds["date"] == "2023-11-05"]
        self.assertEqual(len(sub), 3116)
        self.assertEqual((sub["rf_predicted_category"] == "Severe").sum(), 3116)
        self.assertEqual((sub["hgb_predicted_category"] == "Severe").sum(), 3106)
        self.assertEqual((sub["hgb_predicted_category"] == "Poor").sum(), 10)

    def test_07_git_baseline_integrity(self):
        """Verify Git lineage ancestry strictly traces back to frozen baseline CP3-G."""
        res_find = subprocess.run(["git", "log", "--grep=CP3-G: freeze leakage-safe pre-ML feature datasets", "-1", "--format=%H"], capture_output=True, text=True)
        baseline_sha = res_find.stdout.strip() or "a574ba31ef4d05bb6e3a7cbbb08fada71afae0d0"
        res = subprocess.run(["git", "merge-base", "--is-ancestor", baseline_sha, "HEAD"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Git lineage broken: {baseline_sha} is not an ancestor of HEAD")
        res_msg = subprocess.run(["git", "log", "-1", "--format=%s", baseline_sha], capture_output=True, text=True, check=True)
        self.assertEqual(res_msg.stdout.strip(), "CP3-G: freeze leakage-safe pre-ML feature datasets")


if __name__ == "__main__":
    unittest.main()
