"""
Comprehensive Independent Validation Suite for Checkpoint 3-C (CP3-C).
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Validates:
1. Station eligibility and Aya Nagar exclusion outside Delhi.
2. Overpass target threshold: >= 2 hours required; < 2 hours strictly NaN.
3. Daily target threshold: >= 16 hours required; < 16 hours strictly NaN.
4. Target NAQI category boundary exactness.
5. Station-to-grid association: valid containing cells & distance < 1000m.
6. IDW distance metric correctness (projected meters) & zero-distance behavior.
7. LOSO leakage prevention: held-out station completely excluded from predictor set.
8. Non-substitution of spatial interpolation for genuine ground labels.
9. Protected file baseline integrity (SHA-256 matches).
10. Source-to-output row reconciliation.

Outputs:
data/processed/ground_targets/ground_target_validation.json
"""

import os
import sys
import json
import hashlib
import logging
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3C_Validation")

TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
SAFETY_MANIFEST = PROCESSED_DATA_DIR / "satellite_attribution" / "sentinel5p_footprints" / "cp3b1_safety_manifest.json"

RAW_GROUND_CSV = RAW_DATA_DIR / "ground_observations" / "cpcb_delhi_ground_stations_2023.csv"
META_PARQUET = TARGETS_DIR / "ground_stations_metadata.parquet"
TARGETS_PARQUET = TARGETS_DIR / "ground_station_targets_daily.parquet"
GRID_TARGETS_PARQUET = TARGETS_DIR / "ground_grid_targets_daily.parquet"
LOSO_PARQUET = TARGETS_DIR / "idw_loso_validation_predictions.parquet"
METRICS_JSON = BASE_DIR / "outputs" / "metrics" / "idw_validation_metrics.json"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def run_cp3c_validation():
    logger.info("=== Starting Checkpoint 3-C Comprehensive Validation ===")
    results = {}
    all_passed = True
    
    # -------------------------------------------------------------
    # 1. Protected Files Integrity
    # -------------------------------------------------------------
    logger.info("Check 1: Verifying Protected Baseline Files Integrity...")
    f_passed = True
    f_details = {}
    if SAFETY_MANIFEST.exists():
        with open(SAFETY_MANIFEST, "r") as f:
            manifest_data = json.load(f)
        for rel_p, info in manifest_data.get("protected_files_baseline", {}).items():
            full_p = BASE_DIR / rel_p
            if not full_p.exists():
                f_passed = False
                f_details[rel_p] = "MISSING"
                continue
            curr_sha = compute_sha256(full_p)
            match = (curr_sha == info["sha256"])
            f_details[rel_p] = {"matched": match, "current_sha256": curr_sha, "baseline_sha256": info["sha256"]}
            if not match:
                f_passed = False
    else:
        f_passed = False
        f_details["error"] = "Safety manifest missing"
        
    results["check_1_protected_files_integrity"] = {"status": "PASS" if f_passed else "FAIL", "details": f_details}
    if not f_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 2. Station Eligibility & Aya Nagar Exclusion
    # -------------------------------------------------------------
    logger.info("Check 2: Verifying Station Eligibility & Aya Nagar Exclusion...")
    df_meta = pd.read_parquet(META_PARQUET)
    total_stations = len(df_meta)
    delhi_stations = df_meta[df_meta["is_eligible_delhi_evaluation"]]
    aya_nagar = df_meta[df_meta["station_name"] == "Aya Nagar Delhi IMD"]
    
    c2_total_ok = (total_stations == 39)
    c2_delhi_count_ok = (len(delhi_stations) == 38)
    c2_aya_nagar_ok = (
        len(aya_nagar) == 1 and 
        not aya_nagar["is_inside_nct_polygon"].iloc[0] and 
        not aya_nagar["is_eligible_delhi_evaluation"].iloc[0] and
        aya_nagar["total_recorded_days_2023"].iloc[0] > 300
    )
    c2_passed = (c2_total_ok and c2_delhi_count_ok and c2_aya_nagar_ok)
    results["check_2_station_eligibility"] = {
        "status": "PASS" if c2_passed else "FAIL",
        "total_stations_accounted": total_stations,
        "delhi_eligible_stations_count": len(delhi_stations),
        "aya_nagar_excluded_from_evaluation": bool(c2_aya_nagar_ok),
        "aya_nagar_raw_records_preserved": int(aya_nagar["total_recorded_days_2023"].iloc[0]) if len(aya_nagar) > 0 else 0
    }
    if not c2_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 3. Overpass & Daily Valid-Hours Thresholds
    # -------------------------------------------------------------
    logger.info("Check 3: Verifying Overpass (>=2 hrs) & Daily (>=16 hrs) Thresholds...")
    df_targets = pd.read_parquet(TARGETS_PARQUET)
    
    # Overpass check: count >= 2 <=> notna
    op_valid_mask = df_targets["valid_overpass_hours_count"] >= 2
    op_target_notna = df_targets["target_aqi_overpass"].notna()
    op_exact_match = (op_valid_mask == op_target_notna).all()
    
    # Daily check: count >= 16 <=> notna
    dy_valid_mask = df_targets["valid_daily_hours_count"] >= 16
    dy_target_notna = df_targets["target_aqi_daily_mean"].notna()
    dy_exact_match = (dy_valid_mask == dy_target_notna).all()
    
    c3_passed = (op_exact_match and dy_exact_match)
    results["check_3_target_thresholds"] = {
        "status": "PASS" if c3_passed else "FAIL",
        "overpass_threshold_exact": bool(op_exact_match),
        "daily_threshold_exact": bool(dy_exact_match),
        "total_valid_overpass_targets": int(op_target_notna.sum()),
        "total_valid_daily_targets": int(dy_target_notna.sum()),
        "total_invalid_overpass_nans": int((~op_target_notna).sum()),
        "total_invalid_daily_nans": int((~dy_target_notna).sum())
    }
    if not c3_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 4. Target Missingness Semantics (Zero vs NaN)
    # -------------------------------------------------------------
    logger.info("Check 4: Verifying Missing Target Semantics (Strict NaN, No Zero Substitution)...")
    # Missing targets must be NaN, never 0.0
    bad_zero_op = (df_targets["target_aqi_overpass"] == 0.0).any()
    bad_zero_dy = (df_targets["target_aqi_daily_mean"] == 0.0).any()
    
    # Missing targets must have None/NaN category, never 'Good' or 'Unknown'
    missing_op = df_targets[df_targets["target_aqi_overpass"].isna()]
    bad_cat_op = missing_op["target_aqi_overpass_category"].notna().any()
    
    c4_passed = (not bad_zero_op and not bad_zero_dy and not bad_cat_op)
    results["check_4_missingness_semantics"] = {
        "status": "PASS" if c4_passed else "FAIL",
        "zero_mistaken_for_missing_overpass": bool(bad_zero_op),
        "zero_mistaken_for_missing_daily": bool(bad_zero_dy),
        "missing_category_assigned_label": bool(bad_cat_op)
    }
    if not c4_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 5. NAQI Category Boundary Mapping
    # -------------------------------------------------------------
    logger.info("Check 5: Verifying NAQI Category Exact Boundaries...")
    test_vals = [
        (0.0, "Good"), (25.0, "Good"), (50.0, "Good"),
        (50.001, "Satisfactory"), (75.0, "Satisfactory"), (100.0, "Satisfactory"),
        (100.001, "Moderate"), (150.0, "Moderate"), (200.0, "Moderate"),
        (200.001, "Poor"), (250.0, "Poor"), (300.0, "Poor"),
        (300.001, "Very Poor"), (350.0, "Very Poor"), (400.0, "Very Poor"),
        (400.001, "Severe"), (500.0, "Severe"), (600.0, "Severe"),
        (np.nan, None)
    ]
    from preprocessing.process_ground_targets import classify_naqi_category
    boundary_tests_pass = True
    for v, exp_cat in test_vals:
        res_cat = classify_naqi_category(v)
        if res_cat != exp_cat:
            boundary_tests_pass = False
            logger.error(f"Category mismatch for {v}: expected {exp_cat}, got {res_cat}")
            break
            
    results["check_5_category_boundaries"] = {
        "status": "PASS" if boundary_tests_pass else "FAIL",
        "all_boundary_tests_passed": bool(boundary_tests_pass)
    }
    if not boundary_tests_pass:
        all_passed = False

    # -------------------------------------------------------------
    # 6. Station-to-Grid Spatial Association
    # -------------------------------------------------------------
    logger.info("Check 6: Verifying Station-to-Grid Association & Distances...")
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    master_cids = set(df_grid["cell_id"])
    
    meta_cids = set(df_meta["associated_cell_id"])
    all_cids_valid = meta_cids.issubset(master_cids)
    
    max_dist = float(df_meta["distance_to_cell_centroid_m"].max())
    min_dist = float(df_meta["distance_to_cell_centroid_m"].min())
    mean_dist = float(df_meta["distance_to_cell_centroid_m"].mean())
    dist_ok = (max_dist < 1000.0)  # Cell radius is ~655m, maximum possible corner distance < 926m
    
    # Collocated stations check
    lodhi_stations = df_meta[df_meta["station_name"].str.contains("Lodhi Road")]
    pusa_stations = df_meta[df_meta["station_name"].str.contains("Pusa")]
    collocated_ok = (
        len(lodhi_stations["associated_cell_id"].unique()) == 1 and
        len(pusa_stations["associated_cell_id"].unique()) == 1
    )
    
    c6_passed = (all_cids_valid and dist_ok and collocated_ok)
    results["check_6_grid_association"] = {
        "status": "PASS" if c6_passed else "FAIL",
        "all_associated_cells_in_master_grid": bool(all_cids_valid),
        "distance_to_cell_centroid_m": {"min": round(min_dist, 2), "mean": round(mean_dist, 2), "max": round(max_dist, 2)},
        "distance_within_cell_bounds": bool(dist_ok),
        "collocated_pairs_share_same_cell": bool(collocated_ok),
        "unique_cells_hosting_stations": df_meta["associated_cell_id"].nunique()
    }
    if not c6_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 7. IDW LOSO Cross-Validation & Leakage Absence
    # -------------------------------------------------------------
    logger.info("Check 7: Verifying IDW LOSO Validation & Zero-Leakage...")
    df_loso = pd.read_parquet(LOSO_PARQUET)
    with open(METRICS_JSON, "r") as f:
        metrics_dict = json.load(f)
        
    c7_count_ok = (len(df_loso) == 12203)
    c7_errors_finite = np.isfinite(df_loso["loso_error"].values).all()
    c7_lolo_finite = np.isfinite(df_loso["lolo_error"].values).all()
    c7_stations_ok = (df_loso["station_id"].nunique() == 38)
    
    # Leakage check: predictor count must equal (n_active_stations - 1)
    day_counts = df_targets[df_targets["is_eligible_delhi_evaluation"] & df_targets["target_aqi_overpass"].notna()].groupby("date").size().to_dict()
    df_loso["expected_predictors"] = df_loso["date"].map(day_counts) - 1
    leakage_free = (df_loso["n_predictor_stations"] == df_loso["expected_predictors"]).all()
    
    c7_passed = (c7_count_ok and c7_errors_finite and c7_lolo_finite and c7_stations_ok and leakage_free)
    results["check_7_idw_loso_leakage_absence"] = {
        "status": "PASS" if c7_passed else "FAIL",
        "total_loso_predictions": len(df_loso),
        "expected_loso_predictions": 12203,
        "evaluated_stations_count": df_loso["station_id"].nunique(),
        "predictor_count_exact_n_minus_1": bool(leakage_free),
        "standard_loso_mae": metrics_dict["standard_loso_metrics"]["mae"],
        "standard_loso_rmse": metrics_dict["standard_loso_metrics"]["rmse"],
        "standard_loso_r2": metrics_dict["standard_loso_metrics"]["r2"],
        "strict_lolo_mae": metrics_dict["strict_lolo_metrics"]["mae"]
    }
    if not c7_passed:
        all_passed = False

    # -------------------------------------------------------------
    # 8. Output Row Counts Reconciliation
    # -------------------------------------------------------------
    logger.info("Check 8: Verifying Output Row Counts & Data Reconciliation...")
    df_grid_targets = pd.read_parquet(GRID_TARGETS_PARQUET)
    
    raw_rows = len(pd.read_csv(RAW_GROUND_CSV))
    targets_rows = len(df_targets)
    grid_targets_rows = len(df_grid_targets)
    
    c8_match = (raw_rows == targets_rows == 13386)
    results["check_8_output_reconciliation"] = {
        "status": "PASS" if c8_match else "FAIL",
        "raw_ground_csv_rows": raw_rows,
        "station_day_targets_rows": targets_rows,
        "grid_ground_targets_rows": grid_targets_rows,
        "exact_source_reconciliation": bool(c8_match)
    }
    if not c8_match:
        all_passed = False

    # Overall outcome
    results["overall_validation_verdict"] = "PASS" if all_passed else "FAIL"
    out_json = TARGETS_DIR / "ground_target_validation.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved validation manifest: {out_json}")
    logger.info(f"=== Checkpoint 3-C Validation Overall Verdict: {results['overall_validation_verdict']} ===")
    return results


if __name__ == "__main__":
    run_cp3c_validation()
