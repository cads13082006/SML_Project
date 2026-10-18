"""
train_station_grouped_models.py - Checkpoint 4 (CP4) Station-Grouped Model Training
==================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

This script executes the leak-free, 5-fold station-grouped cross-validation training
for Random Forest and HistGradientBoosting classifiers.

Key Invariants:
1. Training Fold Exclusivity: Imputers, scalers, and classifiers fit ONLY on cv != k.
2. Collocation Lock: Collocated stations remain strictly in the same fold.
3. Feature Isolation: Canonical 46 predictor features only.
4. Out-of-Fold Evaluation: Predictions generated strictly when a station is held out.
5. Persistent Model Artifacts: Serializes both 5-fold models and full dataset models.
"""

import argparse
import json
import logging
import pathlib
import sys
import time
from typing import Dict, Any

import joblib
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
logger = logging.getLogger("TrainStationGrouped")


def train_and_evaluate_model(
    model_type: str,
    df_train: pd.DataFrame,
    features: list,
    output_dir: pathlib.Path,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """Train model across 5 station-grouped folds and evaluate out-of-fold metrics."""
    logger.info("=" * 75)
    logger.info(f"STARTING 5-FOLD STATION-GROUPED TRAINING: {model_type.upper()}")
    logger.info("=" * 75)

    # Verify feature isolation
    is_clean, leaked = verify_feature_isolation(df_train, features)
    if not is_clean:
        raise ValueError(f"CRITICAL: Target or station leakage detected in features: {leaked}")

    # Prepare targets
    y_true_cat = df_train[TARGET_COLUMN_CAT].map(CATEGORY_TO_INT).values
    folds = sorted(df_train[FOLD_COLUMN].unique())

    oof_preds = np.zeros(len(df_train), dtype=int)
    oof_probs = np.zeros((len(df_train), len(AQI_CATEGORIES)), dtype=float)

    fold_metrics = {}
    fold_models = {}
    start_time = time.time()

    models_dir = output_dir / "artifacts"
    models_dir.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        fold_start = time.time()
        train_mask = df_train[FOLD_COLUMN] != fold
        test_mask = df_train[FOLD_COLUMN] == fold

        X_train = df_train.loc[train_mask, features]
        y_train = y_true_cat[train_mask]

        X_test = df_train.loc[test_mask, features]
        y_test = y_true_cat[test_mask]

        test_stations = df_train.loc[test_mask, STATION_ID_COLUMN].unique()
        logger.info(
            f"Fold {fold}: Train={len(X_train)} samples, Test={len(X_test)} samples "
            f"({len(test_stations)} held-out stations)"
        )

        # Instantiate fold-isolated pipeline
        pipeline = PipelineFactory.create_model_pipeline(model_type, seed=seed)

        # Fit strictly on training fold
        pipeline.fit(X_train, y_train)

        # Predict out-of-fold
        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)

        # Handle probability dimension if some classes absent in fold (edge-case safety)
        if probs.shape[1] == len(AQI_CATEGORIES):
            oof_probs[test_mask] = probs
        else:
            classes_in_train = pipeline.named_steps["classifier"].classes_
            for c_idx, c_label in enumerate(classes_in_train):
                oof_probs[test_mask, c_label] = probs[:, c_idx]

        oof_preds[test_mask] = preds

        # Save fold model artifact
        fold_model_path = models_dir / f"{model_type.lower()}_fold_{fold}.joblib"
        joblib.dump(pipeline, fold_model_path)
        fold_models[f"fold_{fold}"] = str(fold_model_path)

        # Evaluate fold metrics
        f_metrics = calculate_multiclass_metrics(y_test, preds)
        fold_elapsed = time.time() - fold_start
        logger.info(
            f"Fold {fold} Finished in {fold_elapsed:.2f}s | "
            f"Acc={f_metrics['accuracy']:.4f}, BalAcc={f_metrics['balanced_accuracy']:.4f}, "
            f"Macro-F1={f_metrics['macro_f1']:.4f}, Weighted-F1={f_metrics['weighted_f1']:.4f}"
        )
        fold_metrics[f"fold_{fold}"] = {
            "test_stations": list(test_stations),
            "test_samples": int(len(X_test)),
            "accuracy": f_metrics["accuracy"],
            "balanced_accuracy": f_metrics["balanced_accuracy"],
            "macro_f1": f_metrics["macro_f1"],
            "weighted_f1": f_metrics["weighted_f1"],
            "per_class": f_metrics["per_class"],
            "model_path": str(fold_model_path),
            "elapsed_seconds": round(fold_elapsed, 2),
        }

    total_cv_time = time.time() - start_time

    # Calculate overall Out-Of-Fold metrics
    overall_metrics = calculate_multiclass_metrics(y_true_cat, oof_preds)
    logger.info("=" * 75)
    logger.info(f"OVERALL OUT-OF-FOLD RESULTS FOR {model_type.upper()} ({total_cv_time:.2f}s):")
    logger.info(f"Accuracy         : {overall_metrics['accuracy']:.4f}")
    logger.info(f"Balanced Accuracy: {overall_metrics['balanced_accuracy']:.4f}")
    logger.info(f"Macro F1-Score   : {overall_metrics['macro_f1']:.4f}")
    logger.info(f"Weighted F1-Score: {overall_metrics['weighted_f1']:.4f}")
    logger.info("-" * 75)
    logger.info("Per-Class Metrics:")
    for cat in AQI_CATEGORIES:
        m = overall_metrics["per_class"][cat]
        logger.info(
            f"  {cat:<15}: Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
            f"F1={m['f1_score']:.4f}, Support={m['support']}"
        )
    logger.info("=" * 75)

    # Save out-of-fold predictions
    output_dir.mkdir(parents=True, exist_ok=True)
    df_oof = df_train[[STATION_ID_COLUMN, "station_name", "date", FOLD_COLUMN, TARGET_COLUMN_CAT, TARGET_COLUMN_CONT]].copy()
    df_oof["predicted_category_int"] = oof_preds
    df_oof["predicted_category"] = [INT_TO_CATEGORY[i] for i in oof_preds]
    for idx, cat in enumerate(AQI_CATEGORIES):
        df_oof[f"prob_{cat}"] = oof_probs[:, idx]

    oof_save_path = output_dir / f"{model_type.lower()}_oof_predictions.parquet"
    df_oof.to_parquet(oof_save_path, index=False)
    logger.info(f"Saved OOF predictions: {oof_save_path}")

    # Now fit full-dataset model on all 12,203 rows for inference deployment
    logger.info(f"Fitting {model_type.upper()} on all 12,203 authentic samples for deployment artifact...")
    full_fit_start = time.time()
    full_pipeline = PipelineFactory.create_model_pipeline(model_type, seed=seed)
    full_pipeline.fit(df_train[features], y_true_cat)
    full_fit_time = time.time() - full_fit_start

    full_model_path = models_dir / f"{model_type.lower()}_full_model.joblib"
    joblib.dump(full_pipeline, full_model_path)
    logger.info(f"Saved deployment model artifact: {full_model_path} ({full_fit_time:.2f}s)")

    # Extract feature importance
    feature_importance_dict = {}
    if model_type.lower() in ["rf", "random_forest", "randomforest"]:
        importances = full_pipeline.named_steps["classifier"].feature_importances_
        feature_importance_dict = {
            feat: float(imp) for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
        }
        fi_df = pd.DataFrame([{"feature": k, "importance": v} for k, v in feature_importance_dict.items()])
        fi_csv_path = output_dir / f"{model_type.lower()}_feature_importance.csv"
        fi_df.to_csv(fi_csv_path, index=False)
        logger.info(f"Saved feature importances: {fi_csv_path}")

    # Save metrics JSON
    metrics_report = {
        "model_name": model_type,
        "n_samples": len(df_train),
        "n_features": len(features),
        "random_seed": seed,
        "cv_elapsed_seconds": round(total_cv_time, 2),
        "full_fit_elapsed_seconds": round(full_fit_time, 2),
        "total_elapsed_seconds": round(total_cv_time + full_fit_time, 2),
        "overall_oof_metrics": overall_metrics,
        "fold_metrics": fold_metrics,
        "full_model_artifact": str(full_model_path),
        "feature_importance": feature_importance_dict,
    }

    metrics_save_path = output_dir / f"{model_type.lower()}_station_grouped_metrics.json"
    with open(metrics_save_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    logger.info(f"Saved metrics report: {metrics_save_path}")

    return metrics_report


def main():
    parser = argparse.ArgumentParser(description="Train CP4 Station-Grouped Models")
    parser.add_argument("--model", type=str, default="all", choices=["rf", "hgb", "all"], help="Model type to train")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Reproducibility random seed")
    args = parser.parse_args()

    # Load frozen training dataset
    train_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_training_dataset.parquet"
    if not train_path.exists():
        logger.error(f"Training dataset not found: {train_path}")
        sys.exit(1)

    df_train = pd.read_parquet(train_path)
    features = load_canonical_features(BASE_DIR)
    output_dir = BASE_DIR / "outputs" / "models"

    models_to_train = ["rf", "hgb"] if args.model == "all" else [args.model]

    all_results = {}
    for m in models_to_train:
        res = train_and_evaluate_model(m, df_train, features, output_dir, seed=args.seed)
        all_results[m] = res


if __name__ == "__main__":
    main()
