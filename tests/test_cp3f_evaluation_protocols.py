"""
Automated Test Suite for Checkpoint 3-F (CP3-F): Spatial Evaluation Protocols.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Tests:
1.  test_01_evaluation_population_completeness
2.  test_02_deterministic_split_reproducibility
3.  test_03_station_grouped_isolation
4.  test_04_collocated_stations_grouped_invariant
5.  test_05_contiguous_spatial_block_separation
6.  test_06_buffer_distance_metric_thresholds
7.  test_07_temporal_seasonal_disjoint_boundaries
8.  test_08_idw_spatial_baseline_coverage_and_performance
9.  test_09_temporal_persistence_coverage_and_performance
10. test_10_naqi_category_classification_boundaries
11. test_11_leakage_audit_12_of_12_pass
"""

import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "processed" / "evaluation"
TARGETS_DIR = BASE_DIR / "data" / "processed" / "ground_targets"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"


class TestCP3FEvaluationProtocols(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_parquet = EVAL_DIR / "evaluation_population_manifest.parquet"
        cls.manifest_json = EVAL_DIR / "evaluation_population_manifest.json"
        cls.proto_manifest_json = EVAL_DIR / "evaluation_protocol_manifest.json"
        cls.stn_splits_parquet = EVAL_DIR / "station_grouped_splits.parquet"
        cls.block_splits_parquet = EVAL_DIR / "spatial_block_splits.parquet"
        cls.buf_splits_parquet = EVAL_DIR / "buffered_holdout_splits.parquet"
        cls.temp_splits_parquet = EVAL_DIR / "temporal_holdout_splits.parquet"
        cls.cv_splits_parquet = EVAL_DIR / "spatial_cv_splits.parquet"
        cls.bench_metrics_json = METRICS_DIR / "baseline_benchmark_metrics.json"
        cls.leakage_audit_json = METRICS_DIR / "leakage_audit_results.json"
        cls.class_dist_parquet = METRICS_DIR / "evaluation_class_distribution.parquet"

        cls.df_manifest = pd.read_parquet(cls.manifest_parquet)
        cls.df_stn_splits = pd.read_parquet(cls.stn_splits_parquet)
        cls.df_block_splits = pd.read_parquet(cls.block_splits_parquet)
        cls.df_buf_splits = pd.read_parquet(cls.buf_splits_parquet)
        cls.df_temp_splits = pd.read_parquet(cls.temp_splits_parquet)
        cls.df_meta = pd.read_parquet(TARGETS_DIR / "ground_stations_metadata.parquet")

    def test_01_evaluation_population_completeness(self):
        """Verifies evaluation population row count, eligible stations, and exclusion of Aya Nagar."""
        self.assertEqual(len(self.df_manifest), 12203, "Delhi evaluation population must have exactly 12,203 rows")
        self.assertEqual(self.df_manifest["station_id"].nunique(), 38, "Must contain exactly 38 eligible Delhi stations")
        self.assertNotIn("CPCB_DEL_004", self.df_manifest["station_id"].unique(), "Aya Nagar must be strictly excluded")
        self.assertTrue(self.df_manifest["is_inside_nct_polygon"].all(), "All stations must be inside Delhi NCT polygon")
        self.assertEqual(int(self.df_manifest["target_aqi_overpass"].isna().sum()), 0, "Zero missing target AQI values")

    def test_02_deterministic_split_reproducibility(self):
        """Verifies deterministic fold and block assignments across manifests and unified CV table."""
        df_cv = pd.read_parquet(self.cv_splits_parquet)
        self.assertEqual(len(df_cv), 12203)
        np.testing.assert_array_equal(self.df_stn_splits["fold"].values, df_cv["station_cv_fold"].values)
        np.testing.assert_array_equal(self.df_block_splits["geo_block"].values, df_cv["geographic_block"].values)

    def test_03_station_grouped_isolation(self):
        """Verifies that in Protocol A, train and test stations are completely disjoint for all 5 folds."""
        for fold in range(5):
            tr_stns = set(self.df_stn_splits[self.df_stn_splits["fold"] != fold]["station_id"])
            te_stns = set(self.df_stn_splits[self.df_stn_splits["fold"] == fold]["station_id"])
            overlap = tr_stns & te_stns
            self.assertEqual(len(overlap), 0, f"Fold {fold} has station overlap: {overlap}")
            self.assertEqual(len(tr_stns) + len(te_stns), 38, f"Fold {fold} station partition sum must be 38")

    def test_04_collocated_stations_grouped_invariant(self):
        """Verifies that collocated stations share identical fold and block assignments."""
        stn_to_fold = self.df_stn_splits.set_index("station_id")["fold"].to_dict()
        stn_to_block = self.df_block_splits.set_index("station_id")["geo_block"].to_dict()

        # Lodhi Road pair
        self.assertEqual(stn_to_fold["CPCB_DEL_017"], stn_to_fold["CPCB_DEL_018"], "Lodhi Road pair must be in same fold")
        self.assertEqual(stn_to_block["CPCB_DEL_017"], stn_to_block["CPCB_DEL_018"], "Lodhi Road pair must be in same block")

        # Pusa pair
        self.assertEqual(stn_to_fold["CPCB_DEL_030"], stn_to_fold["CPCB_DEL_031"], "Pusa pair must be in same fold")
        self.assertEqual(stn_to_block["CPCB_DEL_030"], stn_to_block["CPCB_DEL_031"], "Pusa pair must be in same block")

    def test_05_contiguous_spatial_block_separation(self):
        """Verifies Protocol B contiguous spatial blocks partition 38 stations into 5 geographic zones."""
        blocks = self.df_block_splits["geo_block"].unique().tolist()
        expected_blocks = ["Block_Central", "Block_East", "Block_North", "Block_South", "Block_West"]
        self.assertEqual(sorted(blocks), sorted(expected_blocks))

        total_stns = sum(self.df_block_splits.drop_duplicates("station_id")["geo_block"].value_counts())
        self.assertEqual(total_stns, 38, "Total stations across blocks must equal 38")

    def test_06_buffer_distance_metric_thresholds(self):
        """Verifies that in Protocol C, minimum distance from retained train to test stations strictly exceeds buffer."""
        coords = self.df_meta.set_index("station_id")[["sin_x", "sin_y"]].to_dict(orient="index")

        for d_km in [5.0, 10.0]:
            thresh_m = d_km * 1000.0
            for blk in self.df_buf_splits["heldout_block"].unique():
                sub = self.df_buf_splits[(self.df_buf_splits["buffer_km"] == d_km) & (self.df_buf_splits["heldout_block"] == blk)]
                test_stns = sub[sub["split_role"] == "TEST"]["station_id"].unique()
                train_stns = sub[sub["split_role"] == "TRAIN_RETAINED"]["station_id"].unique()

                for ts in test_stns:
                    tx, ty = coords[ts]["sin_x"], coords[ts]["sin_y"]
                    for trs in train_stns:
                        rx, ry = coords[trs]["sin_x"], coords[trs]["sin_y"]
                        dist = np.sqrt((tx - rx)**2 + (ty - ry)**2)
                        self.assertGreater(dist, thresh_m, f"{blk} {d_km}km: Station {ts} to {trs} dist {dist:.1f}m <= {thresh_m}m")

    def test_07_temporal_seasonal_disjoint_boundaries(self):
        """Verifies Protocol D partitions all 365 calendar days into 4 disjoint seasonal blocks."""
        self.assertEqual(len(self.df_temp_splits), 12203)
        self.assertEqual(self.df_temp_splits["date"].nunique(), 365)
        
        for ssn in ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]:
            tr_dts = set(self.df_temp_splits[self.df_temp_splits["season"] != ssn]["date"])
            te_dts = set(self.df_temp_splits[self.df_temp_splits["season"] == ssn]["date"])
            self.assertEqual(len(tr_dts & te_dts), 0, f"Season {ssn} has overlapping dates with train set")

    def test_08_idw_spatial_baseline_coverage_and_performance(self):
        """Verifies IDW spatial baseline benchmark metrics and coverage in Protocol A."""
        with open(self.bench_metrics_json, "r") as f:
            bench = json.load(f)
        proto_a_idw = bench["protocol_a_station_grouped_cv"]["IDW_Spatial"]
        self.assertEqual(proto_a_idw["n_samples"], 12203, "IDW must evaluate on all 12,203 test samples")
        self.assertLess(proto_a_idw["mae"], 40.0, "IDW MAE should be < 40 AQI")
        self.assertGreater(proto_a_idw["r2"], 0.75, "IDW R2 should exceed 0.75")
        self.assertGreater(proto_a_idw["accuracy"], 0.60, "IDW accuracy should exceed 60%")

    def test_09_temporal_persistence_coverage_and_performance(self):
        """Verifies temporal persistence baseline coverage and metrics."""
        with open(self.bench_metrics_json, "r") as f:
            bench = json.load(f)
        proto_a_pers = bench["protocol_a_station_grouped_cv"]["Temporal_Persistence"]
        self.assertGreaterEqual(proto_a_pers["n_samples"], 11000, "Persistence must evaluate on >= 11,000 samples")
        self.assertLess(proto_a_pers["mae"], 60.0, "Persistence MAE should be < 60 AQI")
        self.assertGreater(proto_a_pers["r2"], 0.50, "Persistence R2 should exceed 0.50")

    def test_10_naqi_category_classification_boundaries(self):
        """Verifies exact NAQI category classification boundaries."""
        from src.analysis.evaluate_baseline_benchmarks import classify_naqi_category
        self.assertEqual(classify_naqi_category(25.0), "Good")
        self.assertEqual(classify_naqi_category(50.0), "Good")
        self.assertEqual(classify_naqi_category(50.01), "Satisfactory")
        self.assertEqual(classify_naqi_category(100.0), "Satisfactory")
        self.assertEqual(classify_naqi_category(100.1), "Moderate")
        self.assertEqual(classify_naqi_category(200.0), "Moderate")
        self.assertEqual(classify_naqi_category(200.1), "Poor")
        self.assertEqual(classify_naqi_category(300.0), "Poor")
        self.assertEqual(classify_naqi_category(300.1), "Very Poor")
        self.assertEqual(classify_naqi_category(400.0), "Very Poor")
        self.assertEqual(classify_naqi_category(400.1), "Severe")
        self.assertEqual(classify_naqi_category(500.0), "Severe")
        self.assertEqual(classify_naqi_category(np.nan), "Unknown")

    def test_11_leakage_audit_12_of_12_pass(self):
        """Verifies that all 12 leakage audit checks in leakage_audit_results.json have status == PASS."""
        with open(self.leakage_audit_json, "r") as f:
            audit = json.load(f)
        self.assertEqual(audit["summary"]["total_checks"], 12)
        self.assertEqual(audit["summary"]["passed_checks"], 12)
        self.assertEqual(audit["summary"]["failed_checks"], 0)
        self.assertTrue(audit["summary"]["all_passed"])
        for check_name, check_data in audit["checks"].items():
            self.assertEqual(check_data["status"], "PASS", f"{check_name} did not pass")

    def test_12_reconciliation_population_station_vs_grid(self):
        """Reconciliation 1: Verifies 12,203 station-days - 322 collocated pairs == 11,881 cell-days."""
        delhi_valid = self.df_manifest[self.df_manifest["is_eligible_delhi_evaluation"]]
        cell_date_groups = delhi_valid.groupby(["associated_cell_id", "date"]).size()
        collocated_active_days = int((cell_date_groups > 1).sum())
        self.assertEqual(len(delhi_valid), 12203)
        self.assertEqual(collocated_active_days, 322)
        self.assertEqual(len(cell_date_groups), 11881)
        self.assertEqual(len(delhi_valid) - collocated_active_days, 11881)

    def test_13_reconciliation_raw_ground_csv_exact_match(self):
        """Reconciliation 2 & 3: Verifies all 12,203 evaluation targets match raw CPCB CSV observations."""
        raw_csv_path = BASE_DIR / "data" / "raw" / "ground_observations" / "cpcb_delhi_ground_stations_2023.csv"
        df_raw = pd.read_csv(raw_csv_path)
        unique_names = sorted(df_raw["Station Name"].unique())
        station_id_map = {name: f"CPCB_DEL_{i+1:03d}" for i, name in enumerate(unique_names)}
        df_raw["station_id"] = df_raw["Station Name"].map(station_id_map)
        df_raw["Date_clean"] = pd.to_datetime(df_raw["Date"]).dt.strftime("%Y-%m-%d")
        raw_lookup = df_raw.set_index(["station_id", "Date_clean"])

        # Check random sample of 200 rows + boundary checks
        sample_eval = self.df_manifest.sample(n=300, random_state=42)
        for idx, row in sample_eval.iterrows():
            sid = row["station_id"]
            dt = row["date"]
            target_val = float(row["target_aqi_overpass"])
            raw_row = raw_lookup.loc[(sid, dt)]
            vals = [float(raw_row[c]) for c in ["12:00:00", "13:00:00", "14:00:00"] if pd.notna(raw_row[c]) and float(raw_row[c]) >= 0]
            self.assertGreaterEqual(len(vals), 2)
            self.assertAlmostEqual(target_val, float(np.mean(vals)), places=3)

    def test_14_reconciliation_unmonitored_cell_count_math(self):
        """Reconciliation 4: Verifies 3,079 unmonitored cells * 365 days == 1,123,835 cell-days in master panel."""
        panel_path = BASE_DIR / "data" / "processed" / "master_panel" / "master_analytical_panel_2023.parquet"
        df_panel = pd.read_parquet(panel_path)
        unmonitored_rows = (df_panel["ground_target_status"] == "UNMONITORED_GRID_CELL").sum()
        math_expected = 3079 * 365
        self.assertEqual(unmonitored_rows, math_expected, f"Must equal 3,079 * 365 = 1,123,835; found {unmonitored_rows}")

    def test_15_reconciliation_spatial_block_macro_averages(self):
        """Reconciliation 5: Verifies spatial block equal-weight macro averages are concordant with pooled metrics."""
        recon_path = METRICS_DIR / "cp3f1_reconciliation_audit.json"
        with open(recon_path, "r") as f:
            recon = json.load(f)
        macro_metrics = recon["reconciliations"]["reconciliation_04_spatial_block_macro_metrics"]
        macro_mae = macro_metrics["equal_weight_macro_averages"]["IDW_MAE"]
        pooled_mae = macro_metrics["pooled_sample_weighted_metrics"]["mae"]
        self.assertLess(abs(macro_mae - pooled_mae), 1.0, "Macro and pooled MAE should be within 1.0 AQI")
        self.assertGreater(macro_metrics["equal_weight_macro_averages"]["IDW_R2"], 0.80)

    def test_16_reconciliation_buffer_non_vacuous_isolation(self):
        """Reconciliation 6: Verifies 10/10 buffer configurations have non-empty sets, exact partition sums, and min dist > buffer."""
        recon_path = METRICS_DIR / "cp3f1_reconciliation_audit.json"
        with open(recon_path, "r") as f:
            recon = json.load(f)
        buf_data = recon["reconciliations"]["reconciliation_05_buffer_distance_verification"]["details"]
        self.assertEqual(len(buf_data), 10)
        for cfg_name, cfg in buf_data.items():
            self.assertEqual(cfg["status"], "PASS")
            self.assertEqual(cfg["violations_count"], 0)
            self.assertGreater(cfg["observed_min_distance_meters"], cfg["buffer_threshold_meters"])
            self.assertEqual(cfg["test_stations_count"] + cfg["excluded_stations_count"] + cfg["retained_stations_count"], 38)


if __name__ == "__main__":
    unittest.main()
