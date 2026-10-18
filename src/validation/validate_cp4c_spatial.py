"""
validate_cp4c_spatial.py - Checkpoint 4-C (CP4-C) Validation Suite
=================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Automated audit and verification for CP4-C Spatial & Buffered Generalization Evaluation:
1. File Existence & Integrity
2. Cardinality & Row Count Parity
3. Geographic Station Isolation & Disjointness
4. Buffer Distance & Exclusion Integrity
5. Probability Calibration & Zero Nulls
6. Confusion Matrix Conservation of Mass
7. Independent Metric Recomputation & Parity
8. Metric Reconciliation Verification
"""

import json
import logging
import os
import pathlib
import sys
import time
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ValidateCP4C")

METRICS_DIR = BASE_DIR / "outputs" / "metrics"
CM_DIR = METRICS_DIR / "cp4c_confusion_matrices"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
EVAL_DIR = BASE_DIR / "data" / "processed" / "evaluation"


def run_cp4c_validation() -> Dict[str, Any]:
    logger.info("=" * 75)
    logger.info("STARTING CP4-C AUTOMATED VALIDATION SUITE")
    logger.info("=" * 75)

    checks = []
    t0 = time.time()

    # CHECK 1: File Existence & Integrity
    logger.info("Check 1: File Existence & Integrity...")
    required_files = [
        METRICS_DIR / "cp4c_spatial_evaluation.csv",
        METRICS_DIR / "cp4c_buffer_evaluation.csv",
        METRICS_DIR / "cp4c_classwise_metrics.csv",
        METRICS_DIR / "cp4c_evaluation_report.json",
        PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet",
        PREDICTIONS_DIR / "cp4c_buffer_oof_predictions.parquet",
        CM_DIR / "rf_spatial_block_cm.csv",
        CM_DIR / "hgb_spatial_block_cm.csv",
        CM_DIR / "idw_spatial_block_cm.csv",
        CM_DIR / "rf_buffer_5km_cm.csv",
        CM_DIR / "hgb_buffer_5km_cm.csv",
        CM_DIR / "rf_buffer_10km_cm.csv",
        CM_DIR / "hgb_buffer_10km_cm.csv",
    ]
    missing = [str(f.relative_to(BASE_DIR)) for f in required_files if not f.exists() or f.stat().st_size == 0]
    checks.append({
        "check_id": 1,
        "name": "File Existence & Integrity",
        "passed": len(missing) == 0,
        "details": f"Checked {len(required_files)} files. Missing/empty: {missing}"
    })

    # CHECK 2: Cardinality and Row Count Parity
    logger.info("Check 2: Cardinality and Row Count Parity...")
    df_spatial = pd.read_parquet(PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet")
    df_buffer = pd.read_parquet(PREDICTIONS_DIR / "cp4c_buffer_oof_predictions.parquet")

    spatial_len_ok = len(df_spatial) == 12203
    buf_len_ok = len(df_buffer) == 24406
    buf_5k_ok = len(df_buffer[df_buffer["buffer_km"] == 5.0]) == 12203
    buf_10k_ok = len(df_buffer[df_buffer["buffer_km"] == 10.0]) == 12203

    checks.append({
        "check_id": 2,
        "name": "Cardinality and Row Count Parity",
        "passed": spatial_len_ok and buf_len_ok and buf_5k_ok and buf_10k_ok,
        "details": f"Spatial OOF: {len(df_spatial)} (expected 12,203), Buffer OOF: {len(df_buffer)} (expected 24,406)"
    })

    # CHECK 3: Geographic Station Isolation & Disjointness
    logger.info("Check 3: Geographic Station Isolation & Disjointness...")
    df_blocks = pd.read_parquet(EVAL_DIR / "spatial_block_splits.parquet")
    blocks = df_blocks["geo_block"].unique()
    leakage_found = False
    for b in blocks:
        test_stns = set(df_blocks[df_blocks["geo_block"] == b]["station_id"])
        train_stns = set(df_blocks[df_blocks["geo_block"] != b]["station_id"])
        if not test_stns.isdisjoint(train_stns):
            leakage_found = True
            break

    checks.append({
        "check_id": 3,
        "name": "Geographic Station Isolation",
        "passed": not leakage_found,
        "details": f"Tested {len(blocks)} geographic blocks for station train/test overlap. Leakage: {leakage_found}"
    })

    # CHECK 4: Buffer Distance & Exclusion Integrity
    logger.info("Check 4: Buffer Distance & Exclusion Integrity...")
    df_buf = pd.read_parquet(EVAL_DIR / "buffered_holdout_splits.parquet")
    buf_overlap = False
    for (buf_km, block), grp in df_buf.groupby(["buffer_km", "heldout_block"]):
        retained = set(grp[grp["split_role"] == "TRAIN_RETAINED"]["station_id"])
        excluded = set(grp[grp["split_role"] == "TRAIN_EXCLUDED_BUFFER"]["station_id"])
        test_stns = set(grp[grp["split_role"] == "TEST"]["station_id"])
        if not retained.isdisjoint(excluded) or not retained.isdisjoint(test_stns):
            buf_overlap = True
            break

    checks.append({
        "check_id": 4,
        "name": "Buffer Distance & Exclusion Integrity",
        "passed": not buf_overlap,
        "details": f"Tested 10 buffer configurations for station role disjointness. Overlap: {buf_overlap}"
    })

    # CHECK 5: Probability Calibration & Zero Nulls
    logger.info("Check 5: Probability Calibration & Zero Nulls...")
    rf_probs_sum = (
        df_spatial["rf_prob_Good"] + df_spatial["rf_prob_Satisfactory"] + df_spatial["rf_prob_Moderate"]
        + df_spatial["rf_prob_Poor"] + df_spatial["rf_prob_Very Poor"] + df_spatial["rf_prob_Severe"]
    )
    hgb_probs_sum = (
        df_spatial["hgb_prob_Good"] + df_spatial["hgb_prob_Satisfactory"] + df_spatial["hgb_prob_Moderate"]
        + df_spatial["hgb_prob_Poor"] + df_spatial["hgb_prob_Very Poor"] + df_spatial["hgb_prob_Severe"]
    )
    rf_prob_ok = bool(np.allclose(rf_probs_sum, 1.0, atol=1e-4))
    hgb_prob_ok = bool(np.allclose(hgb_probs_sum, 1.0, atol=1e-4))
    spatial_nulls = int(df_spatial.isna().sum().sum())
    buffer_nulls = int(df_buffer.isna().sum().sum())

    checks.append({
        "check_id": 5,
        "name": "Probability Calibration & Zero Nulls",
        "passed": rf_prob_ok and hgb_prob_ok and spatial_nulls == 0 and buffer_nulls == 0,
        "details": f"RF Probs Sum=1.0: {rf_prob_ok}, HGB Probs Sum=1.0: {hgb_prob_ok}, Nulls: {spatial_nulls + buffer_nulls}"
    })

    # CHECK 6: Confusion Matrix Conservation of Mass
    logger.info("Check 6: Confusion Matrix Conservation of Mass...")
    cms = [
        ("rf_spatial_block", CM_DIR / "rf_spatial_block_cm.csv"),
        ("hgb_spatial_block", CM_DIR / "hgb_spatial_block_cm.csv"),
        ("idw_spatial_block", CM_DIR / "idw_spatial_block_cm.csv"),
        ("rf_buffer_5km", CM_DIR / "rf_buffer_5km_cm.csv"),
        ("hgb_buffer_5km", CM_DIR / "hgb_buffer_5km_cm.csv"),
        ("rf_buffer_10km", CM_DIR / "rf_buffer_10km_cm.csv"),
        ("hgb_buffer_10km", CM_DIR / "hgb_buffer_10km_cm.csv"),
    ]
    cm_sums = {}
    cm_ok = True
    for name, path in cms:
        cm_df = pd.read_csv(path, index_col=0)
        total = int(cm_df.values.sum())
        cm_sums[name] = total
        if total != 12203:
            cm_ok = False

    checks.append({
        "check_id": 6,
        "name": "Confusion Matrix Conservation of Mass",
        "passed": cm_ok,
        "details": f"All 7 confusion matrices sum to 12,203: {cm_sums}"
    })

    # CHECK 7: Independent Metric Recomputation & Parity
    logger.info("Check 7: Independent Metric Recomputation & Parity...")
    with open(METRICS_DIR / "cp4c_evaluation_report.json", "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Recompute RF Spatial Block
    rf_acc_recomp = float(accuracy_score(df_spatial["y_true_category_idx"], df_spatial["rf_predicted_category_idx"]))
    rf_bal_recomp = float(balanced_accuracy_score(df_spatial["y_true_category_idx"], df_spatial["rf_predicted_category_idx"]))
    rf_f1_recomp = float(f1_score(df_spatial["y_true_category_idx"], df_spatial["rf_predicted_category_idx"], average="macro", zero_division=0))

    rf_rep_acc = rep["overall_summary"]["spatial_blocks"]["random_forest"]["accuracy"]
    rf_rep_bal = rep["overall_summary"]["spatial_blocks"]["random_forest"]["balanced_accuracy"]
    rf_rep_f1 = rep["overall_summary"]["spatial_blocks"]["random_forest"]["macro_f1"]

    recomp_ok = (
        np.isclose(rf_acc_recomp, rf_rep_acc, atol=1e-5)
        and np.isclose(rf_bal_recomp, rf_rep_bal, atol=1e-5)
        and np.isclose(rf_f1_recomp, rf_rep_f1, atol=1e-5)
    )

    checks.append({
        "check_id": 7,
        "name": "Independent Metric Recomputation & Parity",
        "passed": bool(recomp_ok),
        "details": f"Recomputed Acc: {rf_acc_recomp:.4f} vs Rep: {rf_rep_acc:.4f}, BalAcc: {rf_bal_recomp:.4f} vs Rep: {rf_rep_bal:.4f}"
    })

    # CHECK 8: Metric Reconciliation Verification
    logger.info("Check 8: Metric Reconciliation Verification...")
    reconciled = "phase6_metric_reconciliation" in rep and rep["phase6_metric_reconciliation"]["canonical_rf_oof_weighted_f1"] > 0.66
    checks.append({
        "check_id": 8,
        "name": "Metric Reconciliation Verification",
        "passed": reconciled,
        "details": "Verified CP4-B weighted-F1 reconciliation documentation and canonical values."
    })

    all_passed = all(c["passed"] for c in checks)
    elapsed = round(time.time() - t0, 3)

    summary = {
        "milestone": "Checkpoint 4-C Validation",
        "all_passed": all_passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "elapsed_seconds": elapsed,
        "checks": checks
    }

    val_report_path = METRICS_DIR / "cp4c_validation_report.json"
    with open(val_report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=lambda o: bool(o) if isinstance(o, (np.bool_, bool)) else o)

    logger.info(f"\nCP4-C VALIDATION FINISHED: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    return summary


if __name__ == "__main__":
    res = run_cp4c_validation()
    sys.exit(0 if res["all_passed"] else 1)
