"""
test_cp6f_multiyear_data.py - Unit Test Suite for Multi-Year CPCB Data Acquisition & Validation
==============================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT)
Validates Step 6E and Step 6F Multi-Year CPCB Ground Observation Ingestion, Integrity,
Target Reconstruction, Exact Precision Reconciliation, and NCT Boundary Accounting.
"""

import unittest
import pathlib
import hashlib
import pandas as pd
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

class TestCP6FMultiYearData(unittest.TestCase):
    """Test suite for Step 6E and 6F Multi-Year CPCB Data Acquisition and Validation."""

    @classmethod
    def setUpClass(cls):
        cls.raw_parquet_path = REPO_ROOT / "data" / "raw" / "ground_observations_multiyear" / "cpcb-aqi.parquet"
        cls.multiyear_daily_path = REPO_ROOT / "data" / "processed" / "ground_observations_multiyear" / "delhi_cpcb_multiyear_daily_targets.parquet"
        cls.download_manifest_path = REPO_ROOT / "data" / "manifests" / "multiyear_download_manifest.csv"
        cls.station_inventory_path = REPO_ROOT / "data" / "manifests" / "multiyear_station_inventory.csv"
        cls.quality_report_path = REPO_ROOT / "data" / "manifests" / "multiyear_quality_report.csv"
        cls.canonical_2023_path = REPO_ROOT / "data" / "processed" / "ground_targets" / "ground_station_targets_daily.parquet"
        cls.station_meta_path = REPO_ROOT / "data" / "processed" / "ground_targets" / "ground_stations_metadata.csv"
        cls.reconciliation_csv_path = REPO_ROOT / "outputs" / "tables" / "step6f_2023_station_reconciliation.csv"
        cls.row_audit_csv_path = REPO_ROOT / "outputs" / "tables" / "step6f_row_discrepancy_audit.csv"
        cls.yearly_audit_csv_path = REPO_ROOT / "outputs" / "tables" / "step6f_yearly_coverage_audit.csv"

    def test_01_manifests_exist_and_non_empty(self):
        """Verify that all three Step 6E manifests exist and contain valid structured data."""
        self.assertTrue(self.download_manifest_path.exists(), f"Missing download manifest: {self.download_manifest_path}")
        self.assertTrue(self.station_inventory_path.exists(), f"Missing station inventory: {self.station_inventory_path}")
        self.assertTrue(self.quality_report_path.exists(), f"Missing quality report: {self.quality_report_path}")

        df_dl = pd.read_csv(self.download_manifest_path)
        self.assertGreaterEqual(len(df_dl), 3, "Download manifest must document primary archive and 2024/2025 raw releases.")
        self.assertIn("sha256_checksum", df_dl.columns)
        self.assertIn("download_status", df_dl.columns)

        df_inv = pd.read_csv(self.station_inventory_path)
        self.assertEqual(len(df_inv), 39, "Station inventory must account for all 39 NCT monitored stations.")
        self.assertIn("canonical_station_id", df_inv.columns)
        self.assertIn("is_eligible_delhi_evaluation", df_inv.columns)

        df_qr = pd.read_csv(self.quality_report_path)
        self.assertGreaterEqual(len(df_qr), 6, "Quality report must cover 2017 to 2023 historical years.")
        self.assertIn("annual_completeness_pct", df_qr.columns)
        self.assertIn("severe_cases_count", df_qr.columns)

    def test_02_raw_parquet_hash_integrity(self):
        """Verify raw downloaded parquet file exists, is non-empty, and matches recorded SHA-256."""
        self.assertTrue(self.raw_parquet_path.exists(), f"Raw multiyear parquet missing: {self.raw_parquet_path}")
        size_bytes = self.raw_parquet_path.stat().st_size
        self.assertGreater(size_bytes, 10 * 1024 * 1024, "Raw parquet file size must be > 10 MB.")

        with open(self.raw_parquet_path, "rb") as f:
            computed_sha = hashlib.sha256(f.read()).hexdigest()

        expected_sha = "809e2e8cd994509040a269cd87c23603986dca8170489b2af64b0a39308fae40"
        self.assertEqual(computed_sha, expected_sha, "Raw parquet SHA-256 checksum mismatch!")

        df_dl = pd.read_csv(self.download_manifest_path)
        manifest_sha = df_dl.loc[df_dl["original_filename"] == "cpcb-aqi.parquet", "sha256_checksum"].iloc[0]
        self.assertEqual(manifest_sha, expected_sha, "Manifest SHA-256 does not match verified hash.")

    def test_03_station_inventory_and_aya_nagar_exclusion(self):
        """Verify 38 NCT stations are eligible and Aya Nagar is strictly excluded from NCT evaluation."""
        df_inv = pd.read_csv(self.station_inventory_path)
        eligible = df_inv[df_inv["is_eligible_delhi_evaluation"] == True]
        ineligible = df_inv[df_inv["is_eligible_delhi_evaluation"] == False]

        self.assertEqual(len(eligible), 38, f"Expected exactly 38 eligible Delhi NCT stations, got {len(eligible)}")
        self.assertEqual(len(ineligible), 1, f"Expected exactly 1 ineligible station (Aya Nagar), got {len(ineligible)}")

        aya = df_inv[df_inv["canonical_station_id"] == "CPCB_DEL_004"].iloc[0]
        self.assertIn("Aya Nagar", aya["station_name"])
        self.assertFalse(aya["is_inside_nct_polygon"])
        self.assertFalse(aya["is_eligible_delhi_evaluation"])

    def test_04_target_reconstruction_numerical_parity_and_precision(self):
        """Verify reconstructed 2023 targets match canonical baseline within float32-float64 precision."""
        self.assertTrue(self.canonical_2023_path.exists(), "Canonical 2023 target parquet missing.")
        self.assertTrue(self.multiyear_daily_path.exists(), "Reconstructed multiyear target parquet missing.")

        canon_df = pd.read_parquet(self.canonical_2023_path)
        my_df = pd.read_parquet(self.multiyear_daily_path)

        my_2023 = my_df[my_df["Date"].dt.year == 2023].copy()
        my_2023["Date_str"] = my_2023["Date"].dt.strftime("%Y-%m-%d")
        canon_df["Date_str"] = pd.to_datetime(canon_df["date"]).dt.strftime("%Y-%m-%d")

        merged = pd.merge(
            my_2023,
            canon_df,
            left_on=["Station Name", "Date_str"],
            right_on=["station_name", "Date_str"],
            suffixes=("_reconstructed", "_canonical")
        )

        self.assertGreater(len(merged), 11500, "Reconstructed 2023 data has insufficient row coverage.")

        canon_valid = merged["target_aqi_daily_mean_canonical"].notna()
        recon_valid = merged["is_valid_daily_target"]
        both_valid = merged[canon_valid & recon_valid].copy()
        self.assertEqual(len(both_valid), 12002, "Expected 12,002 valid NCT targets in 2023.")

        # 1. Float32 vs Float64 precision difference: max absolute diff is bounded by epsilon (< 1.5e-5)
        diff_f64 = (both_valid["target_aqi_daily_mean_reconstructed"] - both_valid["target_aqi_mean_canonical" if "target_aqi_mean_canonical" in both_valid else "target_aqi_daily_mean_canonical"]).abs()
        max_diff_f64 = diff_f64.max()
        self.assertLess(max_diff_f64, 1.5e-5, f"Precision difference exceeds float32 epsilon: {max_diff_f64}")

        # 2. When cast to float32, exact bitwise equality must hold on 100% of rows
        recon_f32 = both_valid["target_aqi_daily_mean_reconstructed"].astype("float32")
        diff_f32 = (recon_f32 - both_valid["target_aqi_daily_mean_canonical"]).abs()
        self.assertEqual((diff_f32 == 0.0).sum(), len(both_valid), "Exact float32 bitwise equality failed!")

        # 3. Categorical agreement must be exactly 100.00%
        cat_matches = (both_valid["target_category"] == both_valid["target_aqi_daily_category"]).sum()
        self.assertEqual(cat_matches, len(both_valid), "Categorical agreement is not 100%!")

    def test_05_multiyear_aggregation_and_uniqueness(self):
        """Verify that multiyear targets have zero duplicate (station, date) pairs and >= 16 hr rule."""
        df_my = pd.read_parquet(self.multiyear_daily_path)

        duplicates = df_my.duplicated(subset=["Station Name", "Date"])
        num_duplicates = duplicates.sum()
        self.assertEqual(num_duplicates, 0, f"Found {num_duplicates} duplicate station-date pairs in multiyear targets!")

        invalid_hours_mask = (df_my["valid_hours_count"] < 16) & (df_my["is_valid_daily_target"] == True)
        self.assertEqual(invalid_hours_mask.sum(), 0, "Found records marked valid with < 16 valid hours!")

        valid_hours_mask = (df_my["valid_hours_count"] >= 16) & (df_my["is_valid_daily_target"] == False)
        self.assertEqual(valid_hours_mask.sum(), 0, "Found records marked invalid with >= 16 valid hours!")

    def test_06_multiyear_coverage_continuity_2022_and_2023(self):
        """Verify high data completeness (> 85%) and severe case representation for 2022 and 2023."""
        df_qr = pd.read_csv(self.quality_report_path)

        row_2022 = df_qr[df_qr["calendar_year"] == 2022].iloc[0]
        self.assertEqual(row_2022["eligible_nct_stations"], 38)
        self.assertGreaterEqual(row_2022["annual_completeness_pct"], 88.0)
        self.assertGreater(row_2022["severe_cases_count"], 400)
        self.assertGreater(row_2022["valid_daily_target_days"], 11500)

        row_2023 = df_qr[df_qr["calendar_year"] == 2023].iloc[0]
        self.assertEqual(row_2023["eligible_nct_stations"], 38)
        self.assertGreaterEqual(row_2023["annual_completeness_pct"], 90.0)
        self.assertGreater(row_2023["severe_cases_count"], 800)
        self.assertGreater(row_2023["valid_daily_target_days"], 11500)

    def test_07_2023_station_count_reconciliation_aya_nagar(self):
        """Verify that 100% of the 2023 count difference (348 recorded, 259 valid) is Aya Nagar."""
        self.assertTrue(self.reconciliation_csv_path.exists(), "Reconciliation CSV missing.")
        df_rec = pd.read_csv(self.reconciliation_csv_path)

        # Total delta must match exactly
        total_rec_delta = df_rec["delta_recorded_days"].sum()
        total_val_delta = df_rec["delta_valid_days"].sum()
        self.assertEqual(total_rec_delta, 348, f"Expected recorded delta of 348, got {total_rec_delta}")
        self.assertEqual(total_val_delta, 259, f"Expected valid delta of 259, got {total_val_delta}")

        # Aya Nagar alone accounts for the entire delta
        aya_row = df_rec[df_rec["station_name"].str.contains("Aya Nagar")].iloc[0]
        self.assertEqual(aya_row["delta_recorded_days"], 348)
        self.assertEqual(aya_row["delta_valid_days"], 259)

        # All other 38 stations have zero delta
        non_aya = df_rec[~df_rec["station_name"].str.contains("Aya Nagar")]
        self.assertEqual(non_aya["delta_recorded_days"].sum(), 0)
        self.assertEqual(non_aya["delta_valid_days"].sum(), 0)

    def test_08_reconciliation_artifacts_integrity(self):
        """Verify row-level audit and yearly coverage CSV artifacts exist and are populated."""
        self.assertTrue(self.row_audit_csv_path.exists(), "Row audit CSV missing.")
        self.assertTrue(self.yearly_audit_csv_path.exists(), "Yearly audit CSV missing.")

        df_row = pd.read_csv(self.row_audit_csv_path)
        self.assertEqual(len(df_row), 13386, "Row audit must account for all 13,386 canonical rows.")
        self.assertEqual((df_row["audit_status"] == "DISCREPANCY_FLAG").sum(), 0, "Found unexplained discrepancies!")

        df_yr = pd.read_csv(self.yearly_audit_csv_path)
        self.assertEqual(len(df_yr), 6, "Yearly coverage audit must cover 2018 to 2023.")
        self.assertTrue((df_yr["active_nct_stations"] >= 36).all(), "Each year must have >= 36 active stations.")

if __name__ == "__main__":
    unittest.main()
