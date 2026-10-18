"""
validate_cp4a_readiness.py - Checkpoint 4-A (CP4-A) ML Readiness & Protocol Audit
=================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

This script validates all prerequisites, data freeze integrity, target schemas,
fold isolation invariants, pipeline factory instantiations, and baseline reusability
before beginning model training in CP4-B.

Outputs:
- outputs/metrics/cp4a_readiness_audit_report.json
"""

import hashlib
import json
import logging
import pathlib
import subprocess
import sys
import time
from typing import Dict, Any, List

import numpy as np
import pandas as pd

# Append repo root to sys.path
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.models.model_protocol import (
    DEFAULT_RANDOM_SEED,
    AQI_CATEGORIES,
    CATEGORY_TO_INT,
    INT_TO_CATEGORY,
    TARGET_COLUMN_CAT,
    TARGET_COLUMN_CONT,
    FOLD_COLUMN,
    STATION_ID_COLUMN,
    load_canonical_features,
    PipelineFactory,
    calculate_multiclass_metrics,
    verify_feature_isolation,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP4A_ReadinessValidator")

EXPECTED_GIT_BASELINE = "0e66e00dfcd616424531b7d54e8dfb914dfc60eb"


def run_cp4a_validation() -> Dict[str, Any]:
    """Run comprehensive 10-point audit for Checkpoint 4-A."""
    logger.info("=" * 75)
    logger.info("STARTING CP4-A ML READINESS & MODEL PROTOCOL AUDIT")
    logger.info("=" * 75)

    start_time = time.time()
    results = {}

    train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"
    inf_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_full_grid_inference_2023.parquet"
    hash_path = BASE_DIR / "data" / "processed" / "train_ready" / "dataset_hashes.sha256"
    config_path = BASE_DIR / "configs" / "cp4_model_config.json"

    # ---------------------------------------------------------
    # Check 01: Git Baseline & Clean Working Tree
    # ---------------------------------------------------------
    logger.info("Check 01: Verifying Git Baseline...")
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR).decode().strip()
        git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=BASE_DIR).decode().strip()
        # Clean working tree or only untracked scratch/outputs
        is_clean = len([line for line in git_status.splitlines() if not line.startswith("??")]) == 0
        head_ok = git_head.startswith(EXPECTED_GIT_BASELINE[:7]) or git_head == EXPECTED_GIT_BASELINE
        results["check_01_git_baseline"] = {
            "head": git_head,
            "expected_baseline": EXPECTED_GIT_BASELINE,
            "head_matches_baseline": head_ok,
            "tracked_tree_clean": is_clean,
            "status": "PASS" if (head_ok and is_clean) else "FAIL",
        }
    except Exception as e:
        results["check_01_git_baseline"] = {"error": str(e), "status": "FAIL"}
    logger.info(f"Check 01 Result: {results['check_01_git_baseline']['status']}")

    # ---------------------------------------------------------
    # Check 02: Cryptographic SHA-256 Dataset Freeze Hashes
    # ---------------------------------------------------------
    logger.info("Check 02: Verifying Cryptographic SHA-256 Hashes...")
    hash_results = {}
    all_hashes_pass = True
    if hash_path.exists():
        with open(hash_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                exp_h, rel_p = line.split(maxsplit=1)
                full_p = BASE_DIR / rel_p
                if full_p.exists():
                    actual_h = hashlib.sha256(full_p.read_bytes()).hexdigest()
                    match = (actual_h == exp_h)
                    if not match:
                        all_hashes_pass = False
                    hash_results[rel_p] = {"match": match, "hash": actual_h[:12]}
                else:
                    all_hashes_pass = False
                    hash_results[rel_p] = {"match": False, "error": "file_missing"}
        results["check_02_sha256_hashes"] = {
            "files_checked": len(hash_results),
            "all_match": all_hashes_pass,
            "details": hash_results,
            "status": "PASS" if all_hashes_pass else "FAIL",
        }
    else:
        results["check_02_sha256_hashes"] = {"status": "FAIL", "error": "hash_file_missing"}
    logger.info(f"Check 02 Result: {results['check_02_sha256_hashes']['status']} ({len(hash_results)} files)")

    # Load datasets
    df_train = pd.read_parquet(train_path)
    df_inf = pd.read_parquet(inf_path)
    canonical_features = load_canonical_features(BASE_DIR)

    # ---------------------------------------------------------
    # Check 03: Cardinality & Primary Key Invariants
    # ---------------------------------------------------------
    logger.info("Check 03: Verifying Cardinality & Primary Keys...")
    train_dups = df_train.duplicated(subset=[STATION_ID_COLUMN, "date"]).sum()
    inf_dups = df_inf.duplicated(subset=["cell_id", "date"]).sum()
    card_pass = (
        len(df_train) == 12203
        and len(df_inf) == 1137340
        and df_train[STATION_ID_COLUMN].nunique() == 38
        and df_inf["cell_id"].nunique() == 3116
        and df_train["date"].nunique() == 365
        and df_inf["date"].nunique() == 365
        and train_dups == 0
        and inf_dups == 0
    )
    results["check_03_cardinality"] = {
        "train_rows": len(df_train),
        "inf_rows": len(df_inf),
        "train_stations": df_train[STATION_ID_COLUMN].nunique(),
        "inf_cells": df_inf["cell_id"].nunique(),
        "train_dates": df_train["date"].nunique(),
        "inf_dates": df_inf["date"].nunique(),
        "train_key_duplicates": int(train_dups),
        "inf_key_duplicates": int(inf_dups),
        "status": "PASS" if card_pass else "FAIL",
    }
    logger.info(f"Check 03 Result: {results['check_03_cardinality']['status']}")

    # ---------------------------------------------------------
    # Check 04: Target Schema & NAQI Breakpoints
    # ---------------------------------------------------------
    logger.info("Check 04: Verifying Target Classes & NAQI Breakpoints...")
    cat_counts = df_train[TARGET_COLUMN_CAT].value_counts().to_dict()
    target_nulls = int(df_train[TARGET_COLUMN_CAT].isnull().sum())
    
    # Verify breakpoints
    breakpoint_checks = {}
    bp_pass = True
    bp_ranges = {
        "Good": (0.0, 50.0),
        "Satisfactory": (50.1, 100.0),
        "Moderate": (100.1, 200.0),
        "Poor": (200.1, 300.0),
        "Very Poor": (300.1, 400.0),
        "Severe": (400.1, 500.0),
    }
    for cat, (b_min, b_max) in bp_ranges.items():
        vals = df_train.loc[df_train[TARGET_COLUMN_CAT] == cat, TARGET_COLUMN_CONT]
        actual_min, actual_max = float(vals.min()), float(vals.max())
        valid = (actual_min >= (b_min - 0.2)) and (actual_max <= (b_max + 0.2))
        if not valid:
            bp_pass = False
        breakpoint_checks[cat] = {
            "count": len(vals),
            "min": actual_min,
            "max": actual_max,
            "valid": valid,
        }

    results["check_04_target_integrity"] = {
        "target_nulls": target_nulls,
        "class_counts": cat_counts,
        "breakpoint_checks": breakpoint_checks,
        "status": "PASS" if (target_nulls == 0 and bp_pass and len(cat_counts) == 6) else "FAIL",
    }
    logger.info(f"Check 04 Result: {results['check_04_target_integrity']['status']}")

    # ---------------------------------------------------------
    # Check 05: Feature Schema Parity & Target Isolation
    # ---------------------------------------------------------
    logger.info("Check 05: Verifying Feature Isolation & Schema Parity...")
    is_clean, leaked = verify_feature_isolation(df_train, canonical_features)
    train_has_all = all(col in df_train.columns for col in canonical_features)
    inf_has_all = all(col in df_inf.columns for col in canonical_features)
    order_identical = [col for col in canonical_features if col in df_train.columns] == [col for col in canonical_features if col in df_inf.columns]
    
    # Check dtypes
    dtypes_match = True
    for col in canonical_features:
        if str(df_train[col].dtype) != str(df_inf[col].dtype):
            dtypes_match = False
            break

    feat_pass = is_clean and train_has_all and inf_has_all and order_identical and dtypes_match and len(canonical_features) == 46
    results["check_05_feature_isolation_and_parity"] = {
        "feature_count": len(canonical_features),
        "target_isolated": is_clean,
        "leaked_columns": leaked,
        "train_has_all": train_has_all,
        "inf_has_all": inf_has_all,
        "order_identical": order_identical,
        "dtypes_match": dtypes_match,
        "status": "PASS" if feat_pass else "FAIL",
    }
    logger.info(f"Check 05 Result: {results['check_05_feature_isolation_and_parity']['status']}")

    # ---------------------------------------------------------
    # Check 06: Station Groups & Collocation Lock
    # ---------------------------------------------------------
    logger.info("Check 06: Verifying Station Folds & Collocation...")
    station_fold_map = df_train.groupby(STATION_ID_COLUMN)[FOLD_COLUMN].nunique()
    stations_strictly_one_fold = bool((station_fold_map == 1).all())

    # Verify Pusa & Lodhi Road collocation
    pusa_folds = df_train[df_train["station_name"].str.contains("pusa", case=False, na=False)][FOLD_COLUMN].unique().tolist()
    lodhi_folds = df_train[df_train["station_name"].str.contains("lodhi", case=False, na=False)][FOLD_COLUMN].unique().tolist()
    colloc_pass = (len(pusa_folds) == 1) and (len(lodhi_folds) == 1) and stations_strictly_one_fold

    results["check_06_station_folds_and_collocation"] = {
        "stations_strictly_one_fold": stations_strictly_one_fold,
        "pusa_folds": pusa_folds,
        "lodhi_folds": lodhi_folds,
        "total_folds": int(df_train[FOLD_COLUMN].nunique()),
        "status": "PASS" if colloc_pass else "FAIL",
    }
    logger.info(f"Check 06 Result: {results['check_06_station_folds_and_collocation']['status']}")

    # ---------------------------------------------------------
    # Check 07: Physical Missingness Invariants
    # ---------------------------------------------------------
    logger.info("Check 07: Verifying Physical Missingness Bounds...")
    missing_pct = (df_train[canonical_features].isnull().sum() / len(df_train)) * 100
    features_with_nulls = missing_pct[missing_pct > 0].to_dict()
    
    # Invariant: only MODIS (470, 550, angstrom), S5P (NO2, QA), and wind dir (calm) may have nulls
    allowed_null_features = {
        "modis_mean_aod_047", "modis_mean_aod_055", "modis_angstrom_exponent_470_550",
        "s5p_area_weighted_no2_mol_m2", "s5p_mean_qa",
        "merra2_wind_direction_from_deg", "merra2_wind_dir_sin", "merra2_wind_dir_cos"
    }
    unexpected_nulls = set(features_with_nulls.keys()) - allowed_null_features
    miss_pass = (len(unexpected_nulls) == 0) and (all(pct < 50.0 for pct in features_with_nulls.values()))

    results["check_07_physical_missingness"] = {
        "features_with_nulls_count": len(features_with_nulls),
        "features_with_nulls": {k: round(v, 2) for k, v in features_with_nulls.items()},
        "unexpected_null_features": list(unexpected_nulls),
        "status": "PASS" if miss_pass else "FAIL",
    }
    logger.info(f"Check 07 Result: {results['check_07_physical_missingness']['status']}")

    # ---------------------------------------------------------
    # Check 08: Pipeline Factory & Fold-Isolated Execution
    # ---------------------------------------------------------
    logger.info("Check 08: Testing Pipeline Factory & Fold-Isolated Execution...")
    pipe_pass = True
    try:
        # Create pipelines
        rf_pipe = PipelineFactory.create_random_forest_pipeline(
            params={"n_estimators": 5, "max_depth": 5, "random_state": DEFAULT_RANDOM_SEED, "n_jobs": 1}
        )
        hgb_pipe = PipelineFactory.create_hist_gradient_boosting_pipeline(
            params={"max_iter": 5, "random_state": DEFAULT_RANDOM_SEED}
        )

        # Run test on 200 samples of Fold 0
        train_sample = df_train[df_train[FOLD_COLUMN] != 0].head(200)
        test_sample = df_train[df_train[FOLD_COLUMN] == 0].head(50)

        X_tr = train_sample[canonical_features]
        y_tr = train_sample[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values

        X_te = test_sample[canonical_features]
        y_te = test_sample[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values

        # RF Fit & Predict
        rf_pipe.fit(X_tr, y_tr)
        rf_preds = rf_pipe.predict(X_te)
        rf_probs = rf_pipe.predict_proba(X_te)

        # HGB Fit & Predict (with native NaNs)
        hgb_pipe.fit(X_tr, y_tr)
        hgb_preds = hgb_pipe.predict(X_te)
        hgb_probs = hgb_pipe.predict_proba(X_te)

        # Check probability bounds
        rf_probs_sum = np.allclose(rf_probs.sum(axis=1), 1.0)
        hgb_probs_sum = np.allclose(hgb_probs.sum(axis=1), 1.0)
        pipe_pass = rf_probs_sum and hgb_probs_sum and (len(rf_preds) == 50) and (len(hgb_preds) == 50)

        results["check_08_pipeline_factory"] = {
            "rf_pipeline_instantiated": True,
            "hgb_pipeline_instantiated": True,
            "rf_test_passed": rf_probs_sum,
            "hgb_test_passed": hgb_probs_sum,
            "status": "PASS" if pipe_pass else "FAIL",
        }
    except Exception as e:
        results["check_08_pipeline_factory"] = {"error": str(e), "status": "FAIL"}
    logger.info(f"Check 08 Result: {results['check_08_pipeline_factory']['status']}")

    # ---------------------------------------------------------
    # Check 09: Configuration & Reproducibility Specs
    # ---------------------------------------------------------
    logger.info("Check 09: Verifying Model Configuration Specs...")
    config_pass = False
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config_pass = (
            cfg.get("reproducibility", {}).get("random_seed") == DEFAULT_RANDOM_SEED
            and cfg.get("target_specification", {}).get("num_classes") == 6
            and len(cfg.get("cross_validation_protocol", {}).get("stations_per_fold", {})) == 5
        )
        results["check_09_model_configuration"] = {
            "config_exists": True,
            "random_seed": cfg.get("reproducibility", {}).get("random_seed"),
            "status": "PASS" if config_pass else "FAIL",
        }
    else:
        results["check_09_model_configuration"] = {"config_exists": False, "status": "FAIL"}
    logger.info(f"Check 09 Result: {results['check_09_model_configuration']['status']}")

    # ---------------------------------------------------------
    # Check 10: Evaluation Splits & Baseline Predictions
    # ---------------------------------------------------------
    logger.info("Check 10: Verifying Evaluation Splits & Baselines...")
    eval_files = [
        "baseline_predictions.parquet",
        "station_grouped_splits.parquet",
        "spatial_block_splits.parquet",
        "buffered_holdout_splits.parquet",
    ]
    eval_pass = True
    eval_details = {}
    for ef in eval_files:
        ef_path = BASE_DIR / "data" / "processed" / "evaluation" / ef
        if ef_path.exists():
            df_ef = pd.read_parquet(ef_path)
            eval_details[ef] = {"exists": True, "rows": len(df_ef)}
        else:
            eval_pass = False
            eval_details[ef] = {"exists": False}

    results["check_10_evaluation_splits_reusability"] = {
        "all_evaluation_files_present": eval_pass,
        "details": eval_details,
        "status": "PASS" if eval_pass else "FAIL",
    }
    logger.info(f"Check 10 Result: {results['check_10_evaluation_splits_reusability']['status']}")

    # ---------------------------------------------------------
    # Summary & Report Generation
    # ---------------------------------------------------------
    total_elapsed = time.time() - start_time
    all_pass = all(v.get("status") == "PASS" for v in results.values())
    passed_count = sum(1 for v in results.values() if v.get("status") == "PASS")

    report = {
        "milestone": "Checkpoint 4-A (CP4-A: ML Readiness & Protocol Audit)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": git_head if "git_head" in locals() else "unknown",
        "elapsed_seconds": round(total_elapsed, 2),
        "all_checks_passed": all_pass,
        "passed_checks_count": passed_count,
        "total_checks_count": len(results),
        "checks": results,
    }

    metrics_dir = BASE_DIR / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_path = metrics_dir / "cp4a_readiness_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("=" * 75)
    logger.info(f"CP4-A AUDIT COMPLETE: {'ALL_CHECKS_PASS' if all_pass else 'FAIL'} ({passed_count}/{len(results)} passed in {total_elapsed:.2f}s)")
    logger.info(f"Audit report saved: {report_path}")
    logger.info("=" * 75)

    return report


if __name__ == "__main__":
    report = run_cp4a_validation()
    if not report["all_checks_passed"]:
        sys.exit(1)
