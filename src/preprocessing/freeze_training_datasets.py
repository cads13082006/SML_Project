"""
Dataset Freeze Pipeline for Delhi STAML Modeling.
Milestone: Checkpoint 3-G (CP3-G)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Generates:
1. data/processed/train_ready/delhi_staml_training_dataset.parquet (12,203 rows)
   - Preserves exact 12,203 CP3-F station-day samples, targets, and 5-fold assignments.
   - 46 canonical predictor features X attached from master panel.
   - Physical station metadata strictly isolated from grid predictors.
2. data/processed/train_ready/delhi_staml_full_grid_inference_2023.parquet (1,137,340 rows)
   - Exact 3,116 cells * 365 days with identical 46 features.
   - Zero ground targets, zero station metadata.
3. data/processed/train_ready/fold_imputation_scalers.json
   - Fold-isolated median imputation and scaling parameters for dense ML architectures.
4. data/processed/train_ready/feature_metadata.json & schema_manifest.json
5. data/processed/train_ready/dataset_hashes.sha256
"""

import os
import sys
import json
import hashlib
import logging
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

from src.preprocessing.build_feature_pipeline import (
    engineer_master_features,
    CANONICAL_FEATURE_COLUMNS,
    DELHI_CENTROID_SINU_X_M,
    DELHI_CENTROID_SINU_Y_M
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3G_DatasetFreeze")

MASTER_PANEL_PARQUET = PROCESSED_DATA_DIR / "master_panel" / "master_analytical_panel_2023.parquet"
EVAL_SPLITS_PARQUET = PROCESSED_DATA_DIR / "evaluation" / "spatial_cv_splits.parquet"
STATION_META_PARQUET = PROCESSED_DATA_DIR / "ground_targets" / "ground_stations_metadata.parquet"
TRAIN_READY_DIR = PROCESSED_DATA_DIR / "train_ready"
TRAIN_READY_DIR.mkdir(parents=True, exist_ok=True)

GIT_BASELINE_COMMIT = "68f74df8cdedd455576712d3c3b8af3ea7772b4f"


def compute_sha256(filepath: Path) -> str:
    """Computes SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_dataset_freeze():
    start_time = time.time()
    logger.info("=" * 75)
    logger.info("STARTING CP3-G PRE-ML DATASET FREEZE PIPELINE")
    logger.info("=" * 75)

    # 1. Load Master Panel and Evaluation Splits
    logger.info("Loading Master Analytical Panel (%s)...", MASTER_PANEL_PARQUET)
    df_panel = pd.read_parquet(MASTER_PANEL_PARQUET)
    logger.info("Loaded master panel: %d rows x %d cols", len(df_panel), len(df_panel.columns))

    logger.info("Loading CP3-F Spatial CV Splits (%s)...", EVAL_SPLITS_PARQUET)
    df_eval = pd.read_parquet(EVAL_SPLITS_PARQUET)
    logger.info("Loaded evaluation splits: %d rows x %d cols", len(df_eval), len(df_eval.columns))

    logger.info("Loading Ground Stations Metadata (%s)...", STATION_META_PARQUET)
    df_meta = pd.read_parquet(STATION_META_PARQUET)

    # 2. Engineer Features on Full Master Panel
    logger.info("Executing CP3-G Feature Engineering on full 1,137,340 grid-days...")
    X_panel_features = engineer_master_features(df_panel)
    logger.info("Engineered feature matrix: %d rows x %d features", len(X_panel_features), len(X_panel_features.columns))

    # Verify column count and alignment
    assert list(X_panel_features.columns) == CANONICAL_FEATURE_COLUMNS, "Feature order mismatch"

    # 3. Build Full-Grid Inference Dataset
    logger.info("Assembling Full-Grid Inference Dataset...")
    inference_meta = pd.DataFrame({
        "cell_id": df_panel["cell_id"],
        "date": df_panel["date"],
        "day_of_year": df_panel["day_of_year"].astype(np.int16),
        "is_inside_nct_polygon": df_panel["is_inside_nct_polygon"].astype(bool)
    })
    df_inference = pd.concat([inference_meta, X_panel_features], axis=1)

    out_inference_parquet = TRAIN_READY_DIR / "delhi_staml_full_grid_inference_2023.parquet"
    df_inference.to_parquet(out_inference_parquet, index=False, compression="snappy")
    inf_size_mb = out_inference_parquet.stat().st_size / (1024**2)
    logger.info("Saved Full-Grid Inference Dataset: %s (%.2f MB, %d rows, %d cols)",
                out_inference_parquet, inf_size_mb, len(df_inference), len(df_inference.columns))

    # 4. Build Training Dataset (Preserving exact 12,203 station-day targets & splits)
    logger.info("Assembling Training Dataset (12,203 station-days)...")
    
    # Pre-index panel features by (cell_id, date)
    # To attach grid-level environmental features to each station-day observation
    panel_feature_lookup_df = pd.concat([df_panel[["cell_id", "date"]], X_panel_features], axis=1)
    
    # Merge station-days with corresponding grid features
    df_train_merged = df_eval.merge(
        panel_feature_lookup_df,
        left_on=["associated_cell_id", "date"],
        right_on=["cell_id", "date"],
        how="inner"
    )
    assert len(df_train_merged) == len(df_eval) == 12203, f"Expected 12,203 rows, got {len(df_train_merged)}"

    # Structure training dataset with clear metadata / target / feature blocks
    train_metadata = pd.DataFrame({
        "station_id": df_train_merged["station_id"],
        "station_name": df_train_merged["station_name"],
        "station_latitude": df_train_merged["latitude"].astype(np.float32),
        "station_longitude": df_train_merged["longitude"].astype(np.float32),
        "station_sin_x_m": df_train_merged["sin_x"].astype(np.float32),
        "station_sin_y_m": df_train_merged["sin_y"].astype(np.float32),
        "associated_cell_id": df_train_merged["associated_cell_id"],
        "date": df_train_merged["date"],
        "day_of_year": df_train_merged["day_of_year"].astype(np.int16),
        "station_cv_fold": df_train_merged["station_cv_fold"].astype(np.int8),
        "geographic_block": df_train_merged["geographic_block"]
    })

    train_targets = pd.DataFrame({
        "target_aqi_overpass": df_train_merged["target_aqi_overpass"].astype(np.float32),
        "target_aqi_overpass_category": df_train_merged["target_aqi_overpass_category"]
    })

    train_features = df_train_merged[CANONICAL_FEATURE_COLUMNS]

    df_train = pd.concat([train_metadata, train_targets, train_features], axis=1)
    out_train_parquet = TRAIN_READY_DIR / "delhi_staml_training_dataset.parquet"
    df_train.to_parquet(out_train_parquet, index=False, compression="snappy")
    train_size_mb = out_train_parquet.stat().st_size / (1024**2)
    logger.info("Saved Training Dataset: %s (%.2f MB, %d rows, %d cols)",
                out_train_parquet, train_size_mb, len(df_train), len(df_train.columns))

    # 5. Build Fold-Isolated Imputation & Scaling Pipeline Parameters (For dense ML architectures)
    logger.info("Generating Fold-Isolated Imputation & Scaling Scalers for Protocol A...")
    continuous_features = [
        col for col in CANONICAL_FEATURE_COLUMNS
        if not col.startswith("is_") and not col.startswith("season_") and "missing_" not in col and col != "modis_valid_passes_count"
    ]

    fold_scalers = {
        "metadata": {
            "strategy": "Fold-Isolated Imputation & Standard Scaling",
            "rule": "Parameters fit STRICTLY on training fold (cv != k), applied to test fold (cv == k)",
            "leakage_protection": "Zero global imputation; zero test target / feature leakage",
            "continuous_features_count": len(continuous_features),
            "continuous_features": continuous_features
        },
        "folds": {}
    }

    for fold_k in range(5):
        train_fold_mask = (df_train["station_cv_fold"] != fold_k)
        train_sub = df_train.loc[train_fold_mask, continuous_features]

        # Compute train-fold medians, means, and stds
        medians = train_sub.median().to_dict()
        means = train_sub.mean().to_dict()
        stds = train_sub.std().replace(0.0, 1.0).to_dict()

        fold_scalers["folds"][f"fold_{fold_k}"] = {
            "train_samples_count": int(train_fold_mask.sum()),
            "val_samples_count": int((~train_fold_mask).sum()),
            "feature_medians": {k: round(float(v), 5) if pd.notna(v) else 0.0 for k, v in medians.items()},
            "feature_means": {k: round(float(v), 5) if pd.notna(v) else 0.0 for k, v in means.items()},
            "feature_stds": {k: round(float(v), 5) if pd.notna(v) else 1.0 for k, v in stds.items()}
        }

    out_scalers_json = TRAIN_READY_DIR / "fold_imputation_scalers.json"
    with open(out_scalers_json, "w") as f:
        json.dump(fold_scalers, f, indent=2)
    logger.info("Saved Fold-Isolated Scalers: %s", out_scalers_json)

    # 6. Feature Metadata Dictionary & Schema Manifest
    logger.info("Generating Feature Metadata Dictionary and Schema Manifest...")
    feature_meta_dict = {
        "dataset_metadata": {
            "title": "Delhi STAML Air Quality Prediction Feature Matrix",
            "version": "1.0.0-frozen",
            "frozen_at": datetime.now().isoformat(),
            "git_commit_baseline": GIT_BASELINE_COMMIT,
            "crs": "MODIS Sinusoidal Tile h24v06 (Units: Meters)",
            "wgs84_delhi_centroid": {"lon": 77.115387, "lat": 28.643498},
            "sinusoidal_delhi_centroid_m": {"X": DELHI_CENTROID_SINU_X_M, "Y": DELHI_CENTROID_SINU_Y_M},
            "total_canonical_features": len(CANONICAL_FEATURE_COLUMNS),
            "training_samples": len(df_train),
            "full_grid_inference_samples": len(df_inference)
        },
        "feature_allowlist": CANONICAL_FEATURE_COLUMNS,
        "feature_categories": {
            "spatial_and_geometry": [c for c in CANONICAL_FEATURE_COLUMNS if any(k in c for k in ["sinu_", "centroid", "nct_"])],
            "temporal_calendar": [c for c in CANONICAL_FEATURE_COLUMNS if any(k in c for k in ["doy", "month", "dow", "weekend", "season_"])],
            "meteorology_merra2": [c for c in CANONICAL_FEATURE_COLUMNS if c.startswith("merra2_")],
            "satellite_aerosols_modis": [c for c in CANONICAL_FEATURE_COLUMNS if c.startswith("modis_") and not c.startswith("modis_missing_")],
            "satellite_trace_gas_s5p": [c for c in CANONICAL_FEATURE_COLUMNS if c.startswith("s5p_") and not c.startswith("s5p_missing_")],
            "missingness_indicators": [c for c in CANONICAL_FEATURE_COLUMNS if c.startswith("is_observed_") or "missing_" in c]
        }
    }

    out_feature_meta_json = TRAIN_READY_DIR / "feature_metadata.json"
    with open(out_feature_meta_json, "w") as f:
        json.dump(feature_meta_dict, f, indent=2)
    logger.info("Saved Feature Metadata: %s", out_feature_meta_json)

    # Schema Manifest
    schema_manifest = {
        "training_dataset": {
            "file": "delhi_staml_training_dataset.parquet",
            "rows": len(df_train),
            "columns": len(df_train.columns),
            "metadata_columns": list(train_metadata.columns),
            "target_columns": list(train_targets.columns),
            "feature_columns": CANONICAL_FEATURE_COLUMNS,
            "column_types": {c: str(df_train[c].dtype) for c in df_train.columns}
        },
        "full_grid_inference_dataset": {
            "file": "delhi_staml_full_grid_inference_2023.parquet",
            "rows": len(df_inference),
            "columns": len(df_inference.columns),
            "metadata_columns": list(inference_meta.columns),
            "target_columns": [],
            "feature_columns": CANONICAL_FEATURE_COLUMNS,
            "column_types": {c: str(df_inference[c].dtype) for c in df_inference.columns}
        }
    }
    out_schema_manifest_json = TRAIN_READY_DIR / "schema_manifest.json"
    with open(out_schema_manifest_json, "w") as f:
        json.dump(schema_manifest, f, indent=2)
    logger.info("Saved Schema Manifest: %s", out_schema_manifest_json)

    # 7. Generate Cryptographic SHA-256 Manifest
    logger.info("Generating SHA-256 Hashes for Dataset Freeze...")
    hash_targets = [
        # Frozen datasets & artifacts
        TRAIN_READY_DIR / "delhi_staml_training_dataset.parquet",
        TRAIN_READY_DIR / "delhi_staml_full_grid_inference_2023.parquet",
        TRAIN_READY_DIR / "feature_metadata.json",
        TRAIN_READY_DIR / "schema_manifest.json",
        TRAIN_READY_DIR / "fold_imputation_scalers.json",
        # Source pipeline & split dependencies
        EVAL_SPLITS_PARQUET,
        PROCESSED_DATA_DIR / "evaluation" / "station_grouped_splits.parquet",
        PROCESSED_DATA_DIR / "evaluation" / "spatial_block_splits.parquet",
        PROCESSED_DATA_DIR / "evaluation" / "buffered_holdout_splits.parquet",
        PROCESSED_DATA_DIR / "evaluation" / "temporal_holdout_splits.parquet",
        MASTER_PANEL_PARQUET
    ]

    hash_lines = []
    hash_lines.append(f"# Checkpoint 3-G (CP3-G) Cryptographic Dataset Freeze Hashes")
    hash_lines.append(f"# Generated: {datetime.now().isoformat()}")
    hash_lines.append(f"# Git Baseline Commit: {GIT_BASELINE_COMMIT}")
    hash_lines.append("")

    for target_path in hash_targets:
        if target_path.exists():
            h = compute_sha256(target_path)
            rel_p = target_path.relative_to(BASE_DIR)
            hash_lines.append(f"{h}  {rel_p.as_posix()}")

    out_hashes_file = TRAIN_READY_DIR / "dataset_hashes.sha256"
    with open(out_hashes_file, "w") as f:
        f.write("\n".join(hash_lines) + "\n")
    logger.info("Saved Dataset SHA-256 Manifest: %s", out_hashes_file)

    logger.info("=" * 75)
    logger.info("CP3-G DATASET FREEZE COMPLETE IN %.2f SECONDS", time.time() - start_time)
    logger.info("=" * 75)

    return df_train, df_inference, feature_meta_dict, fold_scalers


if __name__ == "__main__":
    run_dataset_freeze()
