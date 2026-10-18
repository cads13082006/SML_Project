"""
validate_cp4b_training.py - Checkpoint 4-B (CP4-B) Model Training Audit
=======================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Performs an independent audit of all trained model artifacts, Out-Of-Fold (OOF)
predictions, confusion matrices, and feature importances generated in CP4-B.

Outputs:
- outputs/metrics/cp4b_training_validation_report.json
"""

import json
import logging
import pathlib
import sys
import time
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.models.model_protocol import (
    AQI_CATEGORIES,
    CATEGORY_TO_INT,
    TARGET_COLUMN_CAT,
    TARGET_COLUMN_CONT,
    FOLD_COLUMN,
    STATION_ID_COLUMN,
    load_canonical_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP4B_Validator")


def run_cp4b_validation() -> Dict[str, Any]:
    """Execute comprehensive 8-point audit on CP4-B model training deliverables."""
    logger.info("=" * 75)
    logger.info("STARTING CP4-B MODEL TRAINING & ARTIFACT AUDIT")
    logger.info("=" * 75)

    start_time = time.time()
    results = {}

    models_dir = BASE_DIR / "outputs" / "models"
    artifacts_dir = models_dir / "artifacts"
    metrics_dir = BASE_DIR / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Check 01: Model Artifacts Existence & Sizes
    # ---------------------------------------------------------
    logger.info("Check 01: Verifying physical model files and sizes on disk...")
    expected_files = {
        "rf_full_model.joblib": (artifacts_dir, 40_000_000),   # ~70 MB
        "hgb_full_model.joblib": (artifacts_dir, 1_000_000),   # ~1.3 MB
        "rf_oof_predictions.parquet": (models_dir, 400_000),
        "hgb_oof_predictions.parquet": (models_dir, 500_000),
        "rf_feature_importance.csv": (models_dir, 1_000),
        "rf_station_grouped_metrics.json": (models_dir, 5_000),
        "hgb_station_grouped_metrics.json": (models_dir, 5_000),
    }
    for fold in range(5):
        expected_files[f"rf_fold_{fold}.joblib"] = (artifacts_dir, 40_000_000)
        expected_files[f"hgb_fold_{fold}.joblib"] = (artifacts_dir, 2_000_000)

    files_status = {}
    all_files_ok = True
    for fname, (folder, min_size) in expected_files.items():
        fpath = folder / fname
        if fpath.exists():
            sz = fpath.stat().st_size
            ok = sz >= min_size
            files_status[fname] = {"exists": True, "size_bytes": sz, "meets_min_size": ok}
            if not ok:
                all_files_ok = False
        else:
            files_status[fname] = {"exists": False}
            all_files_ok = False

    results["check_01_artifacts_exist"] = {
        "total_files_checked": len(expected_files),
        "all_files_present_and_sized": all_files_ok,
        "details": files_status,
        "status": "PASS" if all_files_ok else "FAIL",
    }
    logger.info(f"Check 01 Result: {results['check_01_artifacts_exist']['status']}")

    # ---------------------------------------------------------
    # Check 02: Model Artifacts Loadable & Actually Fitted
    # ---------------------------------------------------------
    logger.info("Check 02: Verifying models are loadable and fitted...")
    load_ok = True
    model_inspect = {}
    try:
        rf = joblib.load(artifacts_dir / "rf_full_model.joblib")
        hgb = joblib.load(artifacts_dir / "hgb_full_model.joblib")

        rf_clf = rf.named_steps["classifier"]
        hgb_clf = hgb.named_steps["classifier"]

        rf_fitted = hasattr(rf_clf, "classes_") and len(rf_clf.classes_) == 6 and rf_clf.n_features_in_ == 46
        hgb_fitted = hasattr(hgb_clf, "classes_") and len(hgb_clf.classes_) == 6 and hgb_clf.n_features_in_ == 46

        model_inspect["rf"] = {
            "is_fitted": rf_fitted,
            "classes": rf_clf.classes_.tolist(),
            "n_features_in": rf_clf.n_features_in_,
            "n_estimators": len(rf_clf.estimators_),
        }
        model_inspect["hgb"] = {
            "is_fitted": hgb_fitted,
            "classes": hgb_clf.classes_.tolist(),
            "n_features_in": hgb_clf.n_features_in_,
            "n_trees_per_iteration": hgb_clf._n_trees_per_iteration if hasattr(hgb_clf, "_n_trees_per_iteration") else 6,
        }
        load_ok = rf_fitted and hgb_fitted
    except Exception as e:
        load_ok = False
        model_inspect["error"] = str(e)

    results["check_02_models_fitted"] = {
        "load_and_inspect_ok": load_ok,
        "models": model_inspect,
        "status": "PASS" if load_ok else "FAIL",
    }
    logger.info(f"Check 02 Result: {results['check_02_models_fitted']['status']}")

    # ---------------------------------------------------------
    # Check 03: Out-Of-Fold Predictions Cardinality & Completeness
    # ---------------------------------------------------------
    logger.info("Check 03: Verifying OOF predictions cardinality and nulls...")
    df_rf_oof = pd.read_parquet(models_dir / "rf_oof_predictions.parquet")
    df_hgb_oof = pd.read_parquet(models_dir / "hgb_oof_predictions.parquet")

    rf_len_ok = len(df_rf_oof) == 12203
    hgb_len_ok = len(df_hgb_oof) == 12203
    rf_nulls = int(df_rf_oof["predicted_category"].isnull().sum())
    hgb_nulls = int(df_hgb_oof["predicted_category"].isnull().sum())

    # Check probabilities sum to 1.0
    prob_cols = [f"prob_{cat}" for cat in AQI_CATEGORIES]
    rf_probs_sum = np.allclose(df_rf_oof[prob_cols].sum(axis=1), 1.0)
    hgb_probs_sum = np.allclose(df_hgb_oof[prob_cols].sum(axis=1), 1.0)

    oof_card_ok = rf_len_ok and hgb_len_ok and (rf_nulls == 0) and (hgb_nulls == 0) and rf_probs_sum and hgb_probs_sum

    results["check_03_oof_predictions"] = {
        "rf_rows": len(df_rf_oof),
        "hgb_rows": len(df_hgb_oof),
        "expected_rows": 12203,
        "rf_null_predictions": rf_nulls,
        "hgb_null_predictions": hgb_nulls,
        "rf_probabilities_sum_to_1": bool(rf_probs_sum),
        "hgb_probabilities_sum_to_1": bool(hgb_probs_sum),
        "status": "PASS" if oof_card_ok else "FAIL",
    }
    logger.info(f"Check 03 Result: {results['check_03_oof_predictions']['status']}")

    # ---------------------------------------------------------
    # Check 04: Independent Reproduction of Metrics from Parquet
    # ---------------------------------------------------------
    logger.info("Check 04: Re-computing metrics directly from OOF parquet files...")
    y_true_rf = df_rf_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
    y_pred_rf = df_rf_oof["predicted_category_int"].values

    y_true_hgb = df_hgb_oof[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
    y_pred_hgb = df_hgb_oof["predicted_category_int"].values

    rf_acc = float(accuracy_score(y_true_rf, y_pred_rf))
    rf_bal_acc = float(balanced_accuracy_score(y_true_rf, y_pred_rf))
    rf_macro_f1 = float(f1_score(y_true_rf, y_pred_rf, average="macro", zero_division=0))

    hgb_acc = float(accuracy_score(y_true_hgb, y_pred_hgb))
    hgb_bal_acc = float(balanced_accuracy_score(y_true_hgb, y_pred_hgb))
    hgb_macro_f1 = float(f1_score(y_true_hgb, y_pred_hgb, average="macro", zero_division=0))

    # Read saved JSON metrics
    with open(models_dir / "rf_station_grouped_metrics.json", "r", encoding="utf-8") as f:
        rf_json = json.load(f)
    with open(models_dir / "hgb_station_grouped_metrics.json", "r", encoding="utf-8") as f:
        hgb_json = json.load(f)

    rf_match = (
        np.isclose(rf_acc, rf_json["overall_oof_metrics"]["accuracy"])
        and np.isclose(rf_bal_acc, rf_json["overall_oof_metrics"]["balanced_accuracy"])
        and np.isclose(rf_macro_f1, rf_json["overall_oof_metrics"]["macro_f1"])
    )
    hgb_match = (
        np.isclose(hgb_acc, hgb_json["overall_oof_metrics"]["accuracy"])
        and np.isclose(hgb_bal_acc, hgb_json["overall_oof_metrics"]["balanced_accuracy"])
        and np.isclose(hgb_macro_f1, hgb_json["overall_oof_metrics"]["macro_f1"])
    )

    metrics_reproduced = bool(rf_match and hgb_match)
    results["check_04_metrics_reproduction"] = {
        "rf_reproduced_accuracy": round(rf_acc, 4),
        "rf_reproduced_balanced_acc": round(rf_bal_acc, 4),
        "rf_reproduced_macro_f1": round(rf_macro_f1, 4),
        "hgb_reproduced_accuracy": round(hgb_acc, 4),
        "hgb_reproduced_balanced_acc": round(hgb_bal_acc, 4),
        "hgb_reproduced_macro_f1": round(hgb_macro_f1, 4),
        "matches_json_reports": metrics_reproduced,
        "status": "PASS" if metrics_reproduced else "FAIL",
    }
    logger.info(f"Check 04 Result: {results['check_04_metrics_reproduction']['status']}")

    # ---------------------------------------------------------
    # Check 05: Confusion Matrix & Class Support Audit
    # ---------------------------------------------------------
    logger.info("Check 05: Verifying confusion matrix marginals and class support...")
    cm_rf = confusion_matrix(y_true_rf, y_pred_rf, labels=range(6))
    row_sums = cm_rf.sum(axis=1).tolist()
    expected_support = [344, 2069, 5232, 1800, 1893, 865]
    cm_support_ok = (row_sums == expected_support)

    results["check_05_confusion_matrix_support"] = {
        "confusion_matrix_row_sums": row_sums,
        "expected_class_support": expected_support,
        "support_exact_match": cm_support_ok,
        "status": "PASS" if cm_support_ok else "FAIL",
    }
    logger.info(f"Check 05 Result: {results['check_05_confusion_matrix_support']['status']}")

    # ---------------------------------------------------------
    # Check 06: Severe & Very Poor Smog Sensitivity Audit
    # ---------------------------------------------------------
    logger.info("Check 06: Auditing detection sensitivity on hazardous smog classes...")
    # Class 4: Very Poor, Class 5: Severe
    rf_severe_recall = float(cm_rf[5, 5] / expected_support[5])
    rf_vpoor_recall = float(cm_rf[4, 4] / expected_support[4])
    
    cm_hgb = confusion_matrix(y_true_hgb, y_pred_hgb, labels=range(6))
    hgb_severe_recall = float(cm_hgb[5, 5] / expected_support[5])
    hgb_vpoor_recall = float(cm_hgb[4, 4] / expected_support[4])

    sensitivity_ok = (rf_severe_recall >= 0.70) and (hgb_severe_recall >= 0.70)
    results["check_06_smog_sensitivity"] = {
        "rf_severe_recall": round(rf_severe_recall, 4),
        "rf_very_poor_recall": round(rf_vpoor_recall, 4),
        "hgb_severe_recall": round(hgb_severe_recall, 4),
        "hgb_very_poor_recall": round(hgb_vpoor_recall, 4),
        "meets_minimum_sensitivity": sensitivity_ok,
        "status": "PASS" if sensitivity_ok else "FAIL",
    }
    logger.info(f"Check 06 Result: {results['check_06_smog_sensitivity']['status']}")

    # ---------------------------------------------------------
    # Check 07: Feature Importance Integrity
    # ---------------------------------------------------------
    logger.info("Check 07: Auditing feature importance table...")
    df_fi = pd.read_csv(models_dir / "rf_feature_importance.csv")
    fi_len_ok = len(df_fi) == 46
    fi_sum = float(df_fi["importance"].sum())
    fi_sum_ok = np.isclose(fi_sum, 1.0)
    top_3_feats = df_fi.head(3)["feature"].tolist()
    fi_ok = fi_len_ok and fi_sum_ok and all(isinstance(f, str) for f in top_3_feats)

    results["check_07_feature_importance"] = {
        "features_count": len(df_fi),
        "importance_sum": round(fi_sum, 4),
        "top_3_features": top_3_feats,
        "status": "PASS" if fi_ok else "FAIL",
    }
    logger.info(f"Check 07 Result: {results['check_07_feature_importance']['status']}")

    # ---------------------------------------------------------
    # Check 08: Frozen Dataset Hash Immutability
    # ---------------------------------------------------------
    logger.info("Check 08: Verifying frozen training dataset has not been modified...")
    import hashlib
    train_bytes = (BASE_DIR / "data/processed/train_ready/delhi_staml_training_dataset.parquet").read_bytes()
    current_train_hash = hashlib.sha256(train_bytes).hexdigest()
    expected_train_hash = "fef9acdaea2fb34071f4c701f5f388784f14d5ffdb46fbd6a5aa7a85c9ba8b81"
    train_immutable = (current_train_hash == expected_train_hash)

    results["check_08_frozen_immutability"] = {
        "current_hash": current_train_hash,
        "expected_hash": expected_train_hash,
        "is_immutable": train_immutable,
        "status": "PASS" if train_immutable else "FAIL",
    }
    logger.info(f"Check 08 Result: {results['check_08_frozen_immutability']['status']}")

    # ---------------------------------------------------------
    # Summary & Output
    # ---------------------------------------------------------
    total_elapsed = time.time() - start_time
    all_pass = all(v.get("status") == "PASS" for v in results.values())
    passed_count = sum(1 for v in results.values() if v.get("status") == "PASS")

    report = {
        "milestone": "Checkpoint 4-B (CP4-B: Model Training & Artifact Audit)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(total_elapsed, 2),
        "all_checks_passed": all_pass,
        "passed_checks_count": passed_count,
        "total_checks_count": len(results),
        "checks": results,
    }

    report_path = metrics_dir / "cp4b_training_validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: bool(o) if isinstance(o, (np.bool_, bool)) else (float(o) if isinstance(o, np.floating) else (int(o) if isinstance(o, np.integer) else str(o))))

    logger.info("=" * 75)
    logger.info(f"CP4-B AUDIT COMPLETE: {'ALL_CHECKS_PASS' if all_pass else 'FAIL'} ({passed_count}/{len(results)} passed in {total_elapsed:.2f}s)")
    logger.info(f"Audit report saved: {report_path}")
    logger.info("=" * 75)

    return report


if __name__ == "__main__":
    rep = run_cp4b_validation()
    if not rep["all_checks_passed"]:
        sys.exit(1)
