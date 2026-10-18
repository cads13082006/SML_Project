"""
predict_delhi_grid.py - Checkpoint 4 (CP4) Full Delhi Grid Inference
=====================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

Generates authentic model predictions across all 3,116 master grid cells
for all 365 calendar days (1,137,340 total grid-day inferences) using
the trained Random Forest and HistGradientBoosting deployment models.

Key Invariants:
1. Ground Truth Separation: All grid outputs explicitly tagged as MODEL_PREDICTION.
2. Geometry Linkage: Preserves cell_id, sinu_col, sinu_row, and calendar date.
3. Immutability: Zero writes or modifications to frozen CP3-G datasets.
"""

import json
import logging
import pathlib
import sys
import time

import joblib
import numpy as np
import pandas as pd

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.models.model_protocol import (
    AQI_CATEGORIES,
    INT_TO_CATEGORY,
    load_canonical_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DelhiGridPredictor")


def generate_delhi_grid_predictions(
    inference_path: pathlib.Path,
    rf_model_path: pathlib.Path,
    hgb_model_path: pathlib.Path,
    output_dir: pathlib.Path,
    batch_size: int = 150000,
):
    """Run full 1,137,340 row grid inference with trained models."""
    logger.info("=" * 75)
    logger.info("STARTING FULL DELHI GRID INFERENCE FOR 2023 (1,137,340 ROWS)")
    logger.info("=" * 75)

    start_time = time.time()
    features = load_canonical_features(BASE_DIR)

    logger.info(f"Loading inference dataset from: {inference_path}")
    df_inf = pd.read_parquet(inference_path)
    total_rows = len(df_inf)
    logger.info(f"Loaded {total_rows:,} grid-day rows. Validating 46-feature schema parity...")

    for f in features:
        if f not in df_inf.columns:
            raise KeyError(f"Feature {f} missing from inference dataset!")

    logger.info("Feature schema parity verified 100%.")

    logger.info(f"Loading trained models...")
    rf_model = joblib.load(rf_model_path)
    hgb_model = joblib.load(hgb_model_path)
    logger.info("Models loaded successfully.")

    # Prepare prediction arrays
    rf_preds = np.zeros(total_rows, dtype=np.int8)
    hgb_preds = np.zeros(total_rows, dtype=np.int8)

    num_batches = (total_rows + batch_size - 1) // batch_size
    logger.info(f"Generating predictions in {num_batches} batches of {batch_size:,}...")

    X = df_inf[features]

    for b in range(num_batches):
        b_start = b * batch_size
        b_end = min((b + 1) * batch_size, total_rows)
        X_batch = X.iloc[b_start:b_end]

        t0 = time.time()
        rf_p = rf_model.predict(X_batch)
        hgb_p = hgb_model.predict(X_batch)

        rf_preds[b_start:b_end] = rf_p.astype(np.int8)
        hgb_preds[b_start:b_end] = hgb_p.astype(np.int8)
        elapsed = time.time() - t0
        logger.info(f"  Batch {b+1}/{num_batches} [{b_start:,}:{b_end:,}] completed in {elapsed:.2f}s")

    total_pred_time = time.time() - start_time
    logger.info(f"Inference completed in {total_pred_time:.2f}s ({(total_rows / total_pred_time):,.0f} rows/s)")

    # Build output dataframe
    logger.info("Assembling output predictions dataframe...")
    output_dir.mkdir(parents=True, exist_ok=True)

    df_out = pd.DataFrame({
        "cell_id": df_inf["cell_id"],
        "date": df_inf["date"],
        "centroid_lat": df_inf["centroid_lat"],
        "centroid_lon": df_inf["centroid_lon"],
        "sinu_x_m": df_inf["sinu_x_m"],
        "sinu_y_m": df_inf["sinu_y_m"],
        "rf_predicted_category": [INT_TO_CATEGORY[i] for i in rf_preds],
        "hgb_predicted_category": [INT_TO_CATEGORY[i] for i in hgb_preds],
        "rf_class_code": rf_preds,
        "hgb_class_code": hgb_preds,
        "prediction_type": "UNMONITORED_MODEL_PREDICTION",
    })

    # Save full grid predictions parquet
    out_file = output_dir / "delhi_grid_predictions_2023.parquet"
    logger.info(f"Saving full grid predictions to: {out_file}...")
    df_out.to_parquet(out_file, index=False, compression="snappy")
    logger.info(f"Full predictions saved ({out_file.stat().st_size / (1024*1024):.2f} MB)")

    # Build lightweight spatial-temporal summary tables for instantaneous UI rendering
    logger.info("Building lightweight summaries for Streamlit dashboard...")

    # 1. Monthly grid summary (most frequent pollution class per cell per month)
    df_out["month"] = pd.to_datetime(df_out["date"]).dt.month
    monthly_summary = (
        df_out.groupby(["cell_id", "month", "centroid_lat", "centroid_lon"])["rf_predicted_category"]
        .agg(lambda x: x.mode()[0])
        .reset_index()
    )
    monthly_file = output_dir / "delhi_grid_monthly_summary.parquet"
    monthly_summary.to_parquet(monthly_file, index=False)
    logger.info(f"Saved monthly summary: {monthly_file} ({len(monthly_summary):,} rows)")

    # 2. Selected representative dates across seasons for interactive day map
    sample_dates = [
        "2023-01-15",  # Severe Winter smog
        "2023-04-15",  # Pre-monsoon dust/moderate
        "2023-07-15",  # Monsoon clean
        "2023-11-05",  # Post-monsoon stubble/stagnation peak
    ]
    df_samples = df_out[df_out["date"].isin(sample_dates)].copy()
    sample_file = output_dir / "delhi_grid_sample_dates.parquet"
    df_samples.to_parquet(sample_file, index=False)
    logger.info(f"Saved sample dates summary: {sample_file} ({len(df_samples):,} rows)")

    # Summary manifest
    summary_manifest = {
        "dataset_name": "Delhi NCT 1km Spatio-Temporal Grid Model Predictions 2023",
        "total_predictions": total_rows,
        "unique_cells": int(df_inf["cell_id"].nunique()),
        "calendar_days": int(df_inf["date"].nunique()),
        "rf_class_distribution": df_out["rf_predicted_category"].value_counts().to_dict(),
        "hgb_class_distribution": df_out["hgb_predicted_category"].value_counts().to_dict(),
        "elapsed_seconds": round(total_pred_time, 2),
        "output_file": str(out_file),
    }

    manifest_file = output_dir / "delhi_grid_predictions_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(summary_manifest, f, indent=2)
    logger.info(f"Saved summary manifest: {manifest_file}")

    return summary_manifest


def main():
    inf_path = BASE_DIR / "data" / "processed" / "train_ready" / "delhi_staml_full_grid_inference_2023.parquet"
    rf_model_path = BASE_DIR / "outputs" / "models" / "artifacts" / "rf_full_model.joblib"
    hgb_model_path = BASE_DIR / "outputs" / "models" / "artifacts" / "hgb_full_model.joblib"
    output_dir = BASE_DIR / "outputs" / "predictions"

    generate_delhi_grid_predictions(inf_path, rf_model_path, hgb_model_path, output_dir)


if __name__ == "__main__":
    main()
