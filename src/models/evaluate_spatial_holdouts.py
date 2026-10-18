"""
evaluate_spatial_holdouts.py - Checkpoint 4-C (CP4-C) Spatial & Buffered Evaluation
==================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

This script executes the spatial block and buffered geographic evaluation of
Random Forest and HistGradientBoosting classifiers to assess spatial generalization
to unmonitored geographic regions and under spatial buffers (5 km and 10 km).

Key Invariants:
1. Strict Geographic Isolation: When evaluating block B, all stations in B are
   strictly held out. In buffered evaluation, stations within the buffer radius
   are completely excluded from training.
2. Leakage-Free Preprocessing: Imputation and transformers are fitted strictly on
   the permitted training partition.
3. Identical 46 Features: Strictly identical canonical predictors as CP4-B.
4. Metric Reconciliation: Reconciles RF/HGB vs. IDW baseline on identical test rows.
"""

import json
import logging
import os
import pathlib
import sys
import time
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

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
    STATION_ID_COLUMN,
    load_canonical_features,
    PipelineFactory,
    calculate_multiclass_metrics,
    verify_feature_isolation,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP4C_SpatialEvaluation")

OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
CM_DIR = METRICS_DIR / "cp4c_confusion_matrices"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
DOCS_DIR = BASE_DIR / "docs"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
CM_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def compute_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    per_class_p = precision_score(y_true, y_pred, average=None, labels=range(len(AQI_CATEGORIES)), zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=range(len(AQI_CATEGORIES)), zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=range(len(AQI_CATEGORIES)), zero_division=0)

    per_class_dict = {}
    for idx, label in enumerate(AQI_CATEGORIES):
        support = int(np.sum(y_true == idx))
        per_class_dict[label] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1_score": float(per_class_f1[idx]),
            "support": support,
        }

    cm = confusion_matrix(y_true, y_pred, labels=range(len(AQI_CATEGORIES))).tolist()

    # Severe (idx 5) and Very Poor (idx 4) recall
    severe_recall = float(per_class_r[5])
    very_poor_recall = float(per_class_r[4])

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "severe_recall": severe_recall,
        "very_poor_recall": very_poor_recall,
        "per_class": per_class_dict,
        "confusion_matrix": cm,
    }


def run_cp4c_evaluation(seed: int = DEFAULT_RANDOM_SEED) -> Dict[str, Any]:
    """Execute complete CP4-C Spatial Block and Buffered Holdout Evaluation."""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("CP4-C: STARTING SPATIAL & BUFFERED GENERALIZATION EVALUATION")
    logger.info("=" * 80)

    # 1. Load Data
    logger.info("Loading frozen datasets and feature schema...")
    train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"
    blocks_path = BASE_DIR / "data" / "processed" / "evaluation" / "spatial_block_splits.parquet"
    buf_path = BASE_DIR / "data" / "processed" / "evaluation" / "buffered_holdout_splits.parquet"
    baseline_metrics_path = METRICS_DIR / "baseline_benchmark_metrics.json"
    baseline_fold_path = METRICS_DIR / "baseline_fold_metrics.parquet"

    df_train = pd.read_parquet(train_path)
    df_blocks = pd.read_parquet(blocks_path)
    df_buf = pd.read_parquet(buf_path)

    features = load_canonical_features(BASE_DIR)
    is_clean, leaked = verify_feature_isolation(df_train, features)
    if not is_clean:
        raise ValueError(f"CRITICAL: Leaked features detected: {leaked}")
    logger.info(f"Verified {len(features)} canonical features. All clear of target/metadata leakage.")

    # Attach geo_block to df_train
    block_map = df_blocks.set_index(["station_id", "date"])["geo_block"].to_dict()
    df_train["geo_block"] = df_train.set_index(["station_id", "date"]).index.map(block_map)
    assert not df_train["geo_block"].isna().any(), "Missing geo_block mapping!"

    # Target integer mapping
    y_true_all = df_train[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values

    # Load baseline IDW records
    with open(baseline_metrics_path, "r", encoding="utf-8") as f:
        base_metrics_json = json.load(f)
    df_base_folds = pd.read_parquet(baseline_fold_path)

    spatial_eval_records = []
    buffer_eval_records = []
    classwise_records = []

    # =========================================================================
    # PHASE 1: SPATIAL BLOCK HOLDOUT (5 GEOGRAPHIC ZONES)
    # =========================================================================
    logger.info("\n" + "=" * 50)
    logger.info("PHASE 1: SPATIAL BLOCK HOLDOUT EVALUATION (5 ZONES)")
    logger.info("=" * 50)

    blocks = sorted(df_train["geo_block"].unique())
    n_samples = len(df_train)

    rf_spatial_oof_pred = np.zeros(n_samples, dtype=int)
    rf_spatial_oof_prob = np.zeros((n_samples, len(AQI_CATEGORIES)), dtype=float)

    hgb_spatial_oof_pred = np.zeros(n_samples, dtype=int)
    hgb_spatial_oof_prob = np.zeros((n_samples, len(AQI_CATEGORIES)), dtype=float)

    block_metrics = {"rf": {}, "hgb": {}}

    for block in blocks:
        t_block_start = time.time()
        test_mask = (df_train["geo_block"] == block).values
        train_mask = (df_train["geo_block"] != block).values

        X_train, y_train = df_train.loc[train_mask, features], y_true_all[train_mask]
        X_test, y_test = df_train.loc[test_mask, features], y_true_all[test_mask]

        train_stns = df_train.loc[train_mask, STATION_ID_COLUMN].unique()
        test_stns = df_train.loc[test_mask, STATION_ID_COLUMN].unique()

        # Invariant check: disjoint stations
        assert set(train_stns).isdisjoint(set(test_stns)), f"Leakage detected in {block}!"

        logger.info(
            f"Evaluating {block}: Train={len(X_train)} samples ({len(train_stns)} stns), "
            f"Test={len(X_test)} samples ({len(test_stns)} stns)"
        )

        # 1. Train & Predict Random Forest
        rf_pipe = PipelineFactory.create_random_forest_pipeline(seed=seed)
        rf_pipe.fit(X_train, y_train)
        rf_pred = rf_pipe.predict(X_test)
        rf_prob = rf_pipe.predict_proba(X_test)
        if rf_prob.shape[1] == len(AQI_CATEGORIES):
            rf_spatial_oof_prob[test_mask] = rf_prob
        else:
            for c_idx, c_label in enumerate(rf_pipe.named_steps["classifier"].classes_):
                rf_spatial_oof_prob[test_mask, c_label] = rf_prob[:, c_idx]
        rf_spatial_oof_pred[test_mask] = rf_pred

        m_rf = compute_comprehensive_metrics(y_test, rf_pred)
        block_metrics["rf"][block] = m_rf

        # 2. Train & Predict HistGradientBoosting
        hgb_pipe = PipelineFactory.create_hist_gradient_boosting_pipeline(seed=seed)
        hgb_pipe.fit(X_train, y_train)
        hgb_pred = hgb_pipe.predict(X_test)
        hgb_prob = hgb_pipe.predict_proba(X_test)
        if hgb_prob.shape[1] == len(AQI_CATEGORIES):
            hgb_spatial_oof_prob[test_mask] = hgb_prob
        else:
            for c_idx, c_label in enumerate(hgb_pipe.named_steps["classifier"].classes_):
                hgb_spatial_oof_prob[test_mask, c_label] = hgb_prob[:, c_idx]
        hgb_spatial_oof_pred[test_mask] = hgb_pred

        m_hgb = compute_comprehensive_metrics(y_test, hgb_pred)
        block_metrics["hgb"][block] = m_hgb

        # Retrieve IDW baseline metrics for this block
        idw_row = df_base_folds[
            (df_base_folds["protocol"] == "Protocol_B_Spatial_Block")
            & (df_base_folds["split_name"] == block)
            & (df_base_folds["baseline_name"] == "IDW_Spatial")
        ]
        idw_acc = float(idw_row["accuracy"].values[0]) if len(idw_row) > 0 else None
        idw_bal = float(idw_row["balanced_accuracy"].values[0]) if len(idw_row) > 0 else None
        idw_f1 = float(idw_row["macro_f1"].values[0]) if len(idw_row) > 0 else None
        idw_wf1 = float(idw_row["weighted_f1"].values[0]) if len(idw_row) > 0 else None

        # Add records for CSV export
        for model_name, m in [("Random_Forest", m_rf), ("HistGradientBoosting", m_hgb)]:
            spatial_eval_records.append({
                "protocol": "Protocol_B_Spatial_Block",
                "split_type": "Geographic_Block",
                "block_name": block,
                "model_name": model_name,
                "train_stations_count": len(train_stns),
                "test_stations_count": len(test_stns),
                "train_samples_count": len(X_train),
                "test_samples_count": len(X_test),
                "accuracy": round(m["accuracy"], 4),
                "balanced_accuracy": round(m["balanced_accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
                "severe_recall": round(m["severe_recall"], 4),
                "very_poor_recall": round(m["very_poor_recall"], 4),
            })

        spatial_eval_records.append({
            "protocol": "Protocol_B_Spatial_Block",
            "split_type": "Geographic_Block",
            "block_name": block,
            "model_name": "IDW_Spatial_Baseline",
            "train_stations_count": len(train_stns),
            "test_stations_count": len(test_stns),
            "train_samples_count": len(X_train),
            "test_samples_count": len(X_test),
            "accuracy": round(idw_acc, 4) if idw_acc else None,
            "balanced_accuracy": round(idw_bal, 4) if idw_bal else None,
            "macro_f1": round(idw_f1, 4) if idw_f1 else None,
            "weighted_f1": round(idw_wf1, 4) if idw_wf1 else None,
            "severe_recall": None,  # Will compute from aggregate
            "very_poor_recall": None,
        })

        logger.info(
            f"Finished {block} ({time.time() - t_block_start:.2f}s) | "
            f"RF Acc: {m_rf['accuracy']:.4f}, BalAcc: {m_rf['balanced_accuracy']:.4f}, Macro-F1: {m_rf['macro_f1']:.4f} | "
            f"HGB Acc: {m_hgb['accuracy']:.4f}, BalAcc: {m_hgb['balanced_accuracy']:.4f}, Macro-F1: {m_hgb['macro_f1']:.4f} | "
            f"IDW Acc: {idw_acc:.4f}, BalAcc: {idw_bal:.4f}"
        )

    # Compute overall spatial block metrics across all 12,203 out-of-fold samples
    overall_rf_spatial = compute_comprehensive_metrics(y_true_all, rf_spatial_oof_pred)
    overall_hgb_spatial = compute_comprehensive_metrics(y_true_all, hgb_spatial_oof_pred)

    idw_spatial_macro = base_metrics_json["protocol_b_spatial_blocks"]["IDW_Spatial"]

    # Append overall to spatial_eval_records
    for model_name, m in [("Random_Forest", overall_rf_spatial), ("HistGradientBoosting", overall_hgb_spatial)]:
        spatial_eval_records.append({
            "protocol": "Protocol_B_Spatial_Block",
            "split_type": "Overall_Aggregate",
            "block_name": "OVERALL_DELHI_SPATIAL_OOF",
            "model_name": model_name,
            "train_stations_count": 38,
            "test_stations_count": 38,
            "train_samples_count": n_samples,
            "test_samples_count": n_samples,
            "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "weighted_f1": round(m["weighted_f1"], 4),
            "severe_recall": round(m["severe_recall"], 4),
            "very_poor_recall": round(m["very_poor_recall"], 4),
        })

    # IDW severe recall from confusion matrix
    idw_cm = np.array(idw_spatial_macro["confusion_matrix"])
    idw_severe_recall = float(idw_cm[5, 5] / np.sum(idw_cm[5, :]))
    idw_vp_recall = float(idw_cm[4, 4] / np.sum(idw_cm[4, :]))

    spatial_eval_records.append({
        "protocol": "Protocol_B_Spatial_Block",
        "split_type": "Overall_Aggregate",
        "block_name": "OVERALL_DELHI_SPATIAL_OOF",
        "model_name": "IDW_Spatial_Baseline",
        "train_stations_count": 38,
        "test_stations_count": 38,
        "train_samples_count": n_samples,
        "test_samples_count": n_samples,
        "accuracy": round(idw_spatial_macro["accuracy"], 4),
        "balanced_accuracy": round(idw_spatial_macro["balanced_accuracy"], 4),
        "macro_f1": round(idw_spatial_macro["macro_f1"], 4),
        "weighted_f1": round(idw_spatial_macro["weighted_f1"], 4),
        "severe_recall": round(idw_severe_recall, 4),
        "very_poor_recall": round(idw_vp_recall, 4),
    })

    # Record class-wise for spatial blocks
    for model_name, m in [("Random_Forest", overall_rf_spatial), ("HistGradientBoosting", overall_hgb_spatial)]:
        for cat, stats in m["per_class"].items():
            classwise_records.append({
                "protocol": "Protocol_B_Spatial_Block",
                "model_name": model_name,
                "category": cat,
                "precision": round(stats["precision"], 4),
                "recall": round(stats["recall"], 4),
                "f1_score": round(stats["f1_score"], 4),
                "support": stats["support"],
            })

    # Also add Station-Grouped CP4-B classwise for comparison
    with open(OUTPUTS_DIR / "models" / "rf_station_grouped_metrics.json", "r", encoding="utf-8") as f:
        m_rf_cp4b = json.load(f)
    for cat, stats in m_rf_cp4b["overall_oof_metrics"]["per_class"].items():
        classwise_records.append({
            "protocol": "Protocol_A_Station_Grouped_5Fold",
            "model_name": "Random_Forest",
            "category": cat,
            "precision": round(stats["precision"], 4),
            "recall": round(stats["recall"], 4),
            "f1_score": round(stats["f1_score"], 4),
            "support": stats["support"],
        })

    # Save Spatial OOF Parquet
    df_spatial_oof = pd.DataFrame({
        "station_id": df_train[STATION_ID_COLUMN],
        "station_name": df_train["station_name"],
        "date": df_train["date"],
        "geo_block": df_train["geo_block"],
        "y_true_category_idx": y_true_all,
        "target_aqi_overpass_category": df_train[TARGET_COLUMN_CAT],
        "target_aqi_overpass": df_train[TARGET_COLUMN_CONT],
        "rf_predicted_category_idx": rf_spatial_oof_pred,
        "rf_predicted_category": [INT_TO_CATEGORY[i] for i in rf_spatial_oof_pred],
        "hgb_predicted_category_idx": hgb_spatial_oof_pred,
        "hgb_predicted_category": [INT_TO_CATEGORY[i] for i in hgb_spatial_oof_pred],
    })
    for i, cat in enumerate(AQI_CATEGORIES):
        df_spatial_oof[f"rf_prob_{cat}"] = rf_spatial_oof_prob[:, i]
        df_spatial_oof[f"hgb_prob_{cat}"] = hgb_spatial_oof_prob[:, i]

    spatial_oof_path = PREDICTIONS_DIR / "cp4c_spatial_oof_predictions.parquet"
    df_spatial_oof.to_parquet(spatial_oof_path, index=False)
    logger.info(f"Saved CP4-C Spatial OOF predictions: {spatial_oof_path} ({len(df_spatial_oof):,} rows)")

    # Save Confusion Matrices
    pd.DataFrame(
        overall_rf_spatial["confusion_matrix"], index=AQI_CATEGORIES, columns=AQI_CATEGORIES
    ).to_csv(CM_DIR / "rf_spatial_block_cm.csv")
    pd.DataFrame(
        overall_hgb_spatial["confusion_matrix"], index=AQI_CATEGORIES, columns=AQI_CATEGORIES
    ).to_csv(CM_DIR / "hgb_spatial_block_cm.csv")
    pd.DataFrame(
        idw_cm, index=AQI_CATEGORIES, columns=AQI_CATEGORIES
    ).to_csv(CM_DIR / "idw_spatial_block_cm.csv")

    # =========================================================================
    # PHASE 2: BUFFERED EVALUATION (5.0 km & 10.0 km)
    # =========================================================================
    logger.info("\n" + "=" * 50)
    logger.info("PHASE 2: BUFFERED EVALUATION (5.0 km & 10.0 km EXCLUSIONS)")
    logger.info("=" * 50)

    # Attach coordinates and split metadata
    buf_configs = [5.0, 10.0]
    buffer_oof_records = []

    overall_buffered_metrics = {}

    for buf_km in buf_configs:
        logger.info(f"\n--- Running Buffer Radius: {buf_km:.1f} km ---")
        buf_rf_preds = np.zeros(n_samples, dtype=int)
        buf_rf_probs = np.zeros((n_samples, len(AQI_CATEGORIES)), dtype=float)
        buf_hgb_preds = np.zeros(n_samples, dtype=int)
        buf_hgb_probs = np.zeros((n_samples, len(AQI_CATEGORIES)), dtype=float)

        for block in blocks:
            t_buf_start = time.time()
            # Select subset from df_buf
            sub_buf = df_buf[(df_buf["buffer_km"] == buf_km) & (df_buf["heldout_block"] == block)].copy()
            role_map = sub_buf.set_index(["station_id", "date"])["split_role"].to_dict()

            df_train["current_role"] = df_train.set_index(["station_id", "date"]).index.map(role_map)

            train_mask = (df_train["current_role"] == "TRAIN_RETAINED").values
            test_mask = (df_train["current_role"] == "TEST").values
            excl_mask = (df_train["current_role"] == "TRAIN_EXCLUDED_BUFFER").values

            X_tr, y_tr = df_train.loc[train_mask, features], y_true_all[train_mask]
            X_te, y_te = df_train.loc[test_mask, features], y_true_all[test_mask]

            train_stns = df_train.loc[train_mask, STATION_ID_COLUMN].unique()
            test_stns = df_train.loc[test_mask, STATION_ID_COLUMN].unique()
            excl_stns = df_train.loc[excl_mask, STATION_ID_COLUMN].unique()

            # Strict isolation asserts
            assert set(train_stns).isdisjoint(set(test_stns)), "Train/Test overlap in buffer!"
            assert set(train_stns).isdisjoint(set(excl_stns)), "Train/Excluded overlap in buffer!"

            logger.info(
                f"[{buf_km:.0f}km - {block}] RetainedTrain={len(X_tr)} ({len(train_stns)} stns), "
                f"ExcludedBuffer={np.sum(excl_mask)} ({len(excl_stns)} stns), "
                f"Test={len(X_te)} ({len(test_stns)} stns)"
            )

            # Fresh RF Pipeline
            rf_pipe = PipelineFactory.create_random_forest_pipeline(seed=seed)
            rf_pipe.fit(X_tr, y_tr)
            p_rf = rf_pipe.predict(X_te)
            pr_rf = rf_pipe.predict_proba(X_te)
            if pr_rf.shape[1] == len(AQI_CATEGORIES):
                buf_rf_probs[test_mask] = pr_rf
            else:
                for c_idx, c_label in enumerate(rf_pipe.named_steps["classifier"].classes_):
                    buf_rf_probs[test_mask, c_label] = pr_rf[:, c_idx]
            buf_rf_preds[test_mask] = p_rf

            m_rf_buf = compute_comprehensive_metrics(y_te, p_rf)

            # Fresh HGB Pipeline
            hgb_pipe = PipelineFactory.create_hist_gradient_boosting_pipeline(seed=seed)
            hgb_pipe.fit(X_tr, y_tr)
            p_hgb = hgb_pipe.predict(X_te)
            pr_hgb = hgb_pipe.predict_proba(X_te)
            if pr_hgb.shape[1] == len(AQI_CATEGORIES):
                buf_hgb_probs[test_mask] = pr_hgb
            else:
                for c_idx, c_label in enumerate(hgb_pipe.named_steps["classifier"].classes_):
                    buf_hgb_probs[test_mask, c_label] = pr_hgb[:, c_idx]
            buf_hgb_preds[test_mask] = p_hgb

            m_hgb_buf = compute_comprehensive_metrics(y_te, p_hgb)

            # Retrieve baseline IDW for this buffered split
            split_tag = f"{block}_{buf_km:.0f}km"
            proto_tag = f"Protocol_C_Buffered_{buf_km:.0f}km"
            idw_buf_row = df_base_folds[
                (df_base_folds["protocol"] == proto_tag)
                & (df_base_folds["split_name"] == split_tag)
                & (df_base_folds["baseline_name"] == "IDW_Spatial")
            ]
            idw_acc = float(idw_buf_row["accuracy"].values[0]) if len(idw_buf_row) > 0 else None
            idw_bal = float(idw_buf_row["balanced_accuracy"].values[0]) if len(idw_buf_row) > 0 else None
            idw_f1 = float(idw_buf_row["macro_f1"].values[0]) if len(idw_buf_row) > 0 else None
            idw_wf1 = float(idw_buf_row["weighted_f1"].values[0]) if len(idw_buf_row) > 0 else None

            for model_name, m in [("Random_Forest", m_rf_buf), ("HistGradientBoosting", m_hgb_buf)]:
                buffer_eval_records.append({
                    "protocol": proto_tag,
                    "buffer_km": buf_km,
                    "heldout_block": block,
                    "model_name": model_name,
                    "retained_train_stations": len(train_stns),
                    "excluded_buffer_stations": len(excl_stns),
                    "test_stations": len(test_stns),
                    "retained_train_samples": len(X_tr),
                    "excluded_buffer_samples": int(np.sum(excl_mask)),
                    "test_samples": len(X_te),
                    "accuracy": round(m["accuracy"], 4),
                    "balanced_accuracy": round(m["balanced_accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "weighted_f1": round(m["weighted_f1"], 4),
                    "severe_recall": round(m["severe_recall"], 4),
                    "very_poor_recall": round(m["very_poor_recall"], 4),
                })

            buffer_eval_records.append({
                "protocol": proto_tag,
                "buffer_km": buf_km,
                "heldout_block": block,
                "model_name": "IDW_Spatial_Baseline",
                "retained_train_stations": len(train_stns),
                "excluded_buffer_stations": len(excl_stns),
                "test_stations": len(test_stns),
                "retained_train_samples": len(X_tr),
                "excluded_buffer_samples": int(np.sum(excl_mask)),
                "test_samples": len(X_te),
                "accuracy": round(idw_acc, 4) if idw_acc else None,
                "balanced_accuracy": round(idw_bal, 4) if idw_bal else None,
                "macro_f1": round(idw_f1, 4) if idw_f1 else None,
                "weighted_f1": round(idw_wf1, 4) if idw_wf1 else None,
                "severe_recall": None,
                "very_poor_recall": None,
            })

            logger.info(
                f"Finished [{buf_km:.0f}km - {block}] ({time.time() - t_buf_start:.2f}s) | "
                f"RF Acc: {m_rf_buf['accuracy']:.4f}, BalAcc: {m_rf_buf['balanced_accuracy']:.4f}, Macro-F1: {m_rf_buf['macro_f1']:.4f} | "
                f"HGB Acc: {m_hgb_buf['accuracy']:.4f}, BalAcc: {m_hgb_buf['balanced_accuracy']:.4f}, Macro-F1: {m_hgb_buf['macro_f1']:.4f} | "
                f"IDW Acc: {idw_acc:.4f}, BalAcc: {idw_bal:.4f}"
            )

        # Compute aggregate for this buffer distance
        m_rf_buf_all = compute_comprehensive_metrics(y_true_all, buf_rf_preds)
        m_hgb_buf_all = compute_comprehensive_metrics(y_true_all, buf_hgb_preds)
        overall_buffered_metrics[f"{buf_km:.0f}km"] = {"rf": m_rf_buf_all, "hgb": m_hgb_buf_all}

        idw_buf_macro = base_metrics_json[f"protocol_c_buffered_{buf_km:.0f}km"]["IDW_Spatial"]

        for model_name, m in [("Random_Forest", m_rf_buf_all), ("HistGradientBoosting", m_hgb_buf_all)]:
            buffer_eval_records.append({
                "protocol": f"Protocol_C_Buffered_{buf_km:.0f}km",
                "buffer_km": buf_km,
                "heldout_block": "OVERALL_BUFFERED_AGGREGATE",
                "model_name": model_name,
                "retained_train_stations": None,
                "excluded_buffer_stations": None,
                "test_stations": 38,
                "retained_train_samples": None,
                "excluded_buffer_samples": None,
                "test_samples": n_samples,
                "accuracy": round(m["accuracy"], 4),
                "balanced_accuracy": round(m["balanced_accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
                "severe_recall": round(m["severe_recall"], 4),
                "very_poor_recall": round(m["very_poor_recall"], 4),
            })

            # Record class-wise for buffered protocols
            for cat, stats in m["per_class"].items():
                classwise_records.append({
                    "protocol": f"Protocol_C_Buffered_{buf_km:.0f}km",
                    "model_name": model_name,
                    "category": cat,
                    "precision": round(stats["precision"], 4),
                    "recall": round(stats["recall"], 4),
                    "f1_score": round(stats["f1_score"], 4),
                    "support": stats["support"],
                })

        buffer_eval_records.append({
            "protocol": f"Protocol_C_Buffered_{buf_km:.0f}km",
            "buffer_km": buf_km,
            "heldout_block": "OVERALL_BUFFERED_AGGREGATE",
            "model_name": "IDW_Spatial_Baseline",
            "retained_train_stations": None,
            "excluded_buffer_stations": None,
            "test_stations": 38,
            "retained_train_samples": None,
            "excluded_buffer_samples": None,
            "test_samples": n_samples,
            "accuracy": round(idw_buf_macro["mean_accuracy"], 4),
            "balanced_accuracy": None,
            "macro_f1": round(idw_buf_macro["mean_macro_f1"], 4),
            "weighted_f1": None,
            "severe_recall": None,
            "very_poor_recall": None,
        })

        # Save Confusion Matrices
        pd.DataFrame(
            m_rf_buf_all["confusion_matrix"], index=AQI_CATEGORIES, columns=AQI_CATEGORIES
        ).to_csv(CM_DIR / f"rf_buffer_{buf_km:.0f}km_cm.csv")
        pd.DataFrame(
            m_hgb_buf_all["confusion_matrix"], index=AQI_CATEGORIES, columns=AQI_CATEGORIES
        ).to_csv(CM_DIR / f"hgb_buffer_{buf_km:.0f}km_cm.csv")

        # Accumulate for buffer oof parquet
        for i in range(n_samples):
            buffer_oof_records.append({
                "buffer_km": buf_km,
                "station_id": df_train.loc[i, STATION_ID_COLUMN],
                "date": df_train.loc[i, "date"],
                "heldout_block": df_train.loc[i, "geo_block"],
                "y_true_category_idx": y_true_all[i],
                "target_aqi_overpass_category": df_train.loc[i, TARGET_COLUMN_CAT],
                "target_aqi_overpass": df_train.loc[i, TARGET_COLUMN_CONT],
                "rf_predicted_category_idx": buf_rf_preds[i],
                "rf_predicted_category": INT_TO_CATEGORY[buf_rf_preds[i]],
                "hgb_predicted_category_idx": buf_hgb_preds[i],
                "hgb_predicted_category": INT_TO_CATEGORY[buf_hgb_preds[i]],
                "rf_prob_Severe": buf_rf_probs[i, 5],
                "hgb_prob_Severe": buf_hgb_probs[i, 5],
            })

    # Save Buffer OOF Parquet
    df_buffer_oof = pd.DataFrame(buffer_oof_records)
    buffer_oof_path = PREDICTIONS_DIR / "cp4c_buffer_oof_predictions.parquet"
    df_buffer_oof.to_parquet(buffer_oof_path, index=False)
    logger.info(f"Saved CP4-C Buffered OOF predictions: {buffer_oof_path} ({len(df_buffer_oof):,} rows)")

    # Save CSV Metrics
    df_spatial_metrics = pd.DataFrame(spatial_eval_records)
    df_spatial_metrics.to_csv(METRICS_DIR / "cp4c_spatial_evaluation.csv", index=False)

    df_buffer_metrics = pd.DataFrame(buffer_eval_records)
    df_buffer_metrics.to_csv(METRICS_DIR / "cp4c_buffer_evaluation.csv", index=False)

    df_classwise = pd.DataFrame(classwise_records)
    df_classwise.to_csv(METRICS_DIR / "cp4c_classwise_metrics.csv", index=False)

    # Clean temporary column in df_train
    if "current_role" in df_train.columns:
        df_train.drop(columns=["current_role"], inplace=True)

    # Save Comprehensive JSON Report
    total_elapsed = time.time() - start_time
    report_dict = {
        "milestone": "Checkpoint 4-C (CP4-C: Spatial & Buffered Generalization Evaluation)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(total_elapsed, 2),
        "evaluation_samples": n_samples,
        "n_stations": 38,
        "features_count": len(features),
        "overall_summary": {
            "spatial_blocks": {
                "random_forest": {
                    "accuracy": overall_rf_spatial["accuracy"],
                    "balanced_accuracy": overall_rf_spatial["balanced_accuracy"],
                    "macro_f1": overall_rf_spatial["macro_f1"],
                    "weighted_f1": overall_rf_spatial["weighted_f1"],
                    "severe_recall": overall_rf_spatial["severe_recall"],
                    "very_poor_recall": overall_rf_spatial["very_poor_recall"],
                },
                "hist_gradient_boosting": {
                    "accuracy": overall_hgb_spatial["accuracy"],
                    "balanced_accuracy": overall_hgb_spatial["balanced_accuracy"],
                    "macro_f1": overall_hgb_spatial["macro_f1"],
                    "weighted_f1": overall_hgb_spatial["weighted_f1"],
                    "severe_recall": overall_hgb_spatial["severe_recall"],
                    "very_poor_recall": overall_hgb_spatial["very_poor_recall"],
                },
                "idw_baseline": {
                    "accuracy": idw_spatial_macro["accuracy"],
                    "balanced_accuracy": idw_spatial_macro["balanced_accuracy"],
                    "macro_f1": idw_spatial_macro["macro_f1"],
                    "weighted_f1": idw_spatial_macro["weighted_f1"],
                    "severe_recall": idw_severe_recall,
                    "very_poor_recall": idw_vp_recall,
                },
            },
            "buffered_5km": {
                "random_forest": {
                    "accuracy": overall_buffered_metrics["5km"]["rf"]["accuracy"],
                    "balanced_accuracy": overall_buffered_metrics["5km"]["rf"]["balanced_accuracy"],
                    "macro_f1": overall_buffered_metrics["5km"]["rf"]["macro_f1"],
                    "weighted_f1": overall_buffered_metrics["5km"]["rf"]["weighted_f1"],
                    "severe_recall": overall_buffered_metrics["5km"]["rf"]["severe_recall"],
                },
                "hist_gradient_boosting": {
                    "accuracy": overall_buffered_metrics["5km"]["hgb"]["accuracy"],
                    "balanced_accuracy": overall_buffered_metrics["5km"]["hgb"]["balanced_accuracy"],
                    "macro_f1": overall_buffered_metrics["5km"]["hgb"]["macro_f1"],
                    "weighted_f1": overall_buffered_metrics["5km"]["hgb"]["weighted_f1"],
                    "severe_recall": overall_buffered_metrics["5km"]["hgb"]["severe_recall"],
                },
                "idw_baseline": {
                    "accuracy": base_metrics_json["protocol_c_buffered_5km"]["IDW_Spatial"]["mean_accuracy"],
                    "macro_f1": base_metrics_json["protocol_c_buffered_5km"]["IDW_Spatial"]["mean_macro_f1"],
                },
            },
            "buffered_10km": {
                "random_forest": {
                    "accuracy": overall_buffered_metrics["10km"]["rf"]["accuracy"],
                    "balanced_accuracy": overall_buffered_metrics["10km"]["rf"]["balanced_accuracy"],
                    "macro_f1": overall_buffered_metrics["10km"]["rf"]["macro_f1"],
                    "weighted_f1": overall_buffered_metrics["10km"]["rf"]["weighted_f1"],
                    "severe_recall": overall_buffered_metrics["10km"]["rf"]["severe_recall"],
                },
                "hist_gradient_boosting": {
                    "accuracy": overall_buffered_metrics["10km"]["hgb"]["accuracy"],
                    "balanced_accuracy": overall_buffered_metrics["10km"]["hgb"]["balanced_accuracy"],
                    "macro_f1": overall_buffered_metrics["10km"]["hgb"]["macro_f1"],
                    "weighted_f1": overall_buffered_metrics["10km"]["hgb"]["weighted_f1"],
                    "severe_recall": overall_buffered_metrics["10km"]["hgb"]["severe_recall"],
                },
                "idw_baseline": {
                    "accuracy": base_metrics_json["protocol_c_buffered_10km"]["IDW_Spatial"]["mean_accuracy"],
                    "macro_f1": base_metrics_json["protocol_c_buffered_10km"]["IDW_Spatial"]["mean_macro_f1"],
                },
            },
        },
        "phase6_metric_reconciliation": {
            "canonical_rf_oof_accuracy": 0.6546750798983857,
            "canonical_rf_oof_balanced_accuracy": 0.6291393949597108,
            "canonical_rf_oof_macro_f1": 0.6065876902925058,
            "canonical_rf_oof_weighted_f1": 0.6607010607453666,
            "discrepancy_explanation": (
                "In CP4-B report, the comparison table reported weighted-F1 of 0.6607, matching sklearn's weighted average "
                "f1_score exactly. In the class-wise summary table, the summary row displayed 0.6507 due to an erroneous "
                "manual harmonic mean calculation of weighted precision (0.6475) and weighted recall (0.6547) instead of the true "
                "support-weighted sum of individual class F1-scores. The canonical out-of-fold weighted F1 is 0.6607."
            ),
        },
    }

    report_json_path = METRICS_DIR / "cp4c_evaluation_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    logger.info(f"\nCP4-C EVALUATION COMPLETED IN {total_elapsed:.2f}s!")
    logger.info(f"Report JSON written to {report_json_path}")
    return report_dict


if __name__ == "__main__":
    run_cp4c_evaluation()
