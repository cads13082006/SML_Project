"""
model_protocol.py - Checkpoint 4 (CP4) Model Protocol & Architecture Specification
==================================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb

This module defines the canonical protocol for machine learning model training,
hyperparameter configuration, fold-isolated preprocessing, and evaluation metrics.

Key Invariants:
1. Strict X/y Isolation: Canonical predictor set X contains exactly 46 features.
   Zero target columns, zero station IDs, and zero spatial interpolation outputs.
2. Station-Grouped Evaluation: 5 folds grouped by physical monitoring station.
   Collocated monitors (Pusa, Lodhi Road) are locked into identical folds.
3. Fold-Isolated Preprocessing: All imputation, scaling, and transformers are fitted
   strictly on training folds (cv != k) to guarantee zero data leakage.
4. Multiclass Classification: 6 authentic CPCB NAQI classes:
   Good, Satisfactory, Moderate, Poor, Very Poor, Severe.
"""

from dataclasses import dataclass, field, asdict
import json
import logging
import pathlib
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP4_ModelProtocol")

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent.parent

# Reproducibility Seed
DEFAULT_RANDOM_SEED = 42

# Target Class Definitions & NAQI Breakpoints
AQI_CATEGORIES = [
    "Good",           # 0: [0, 50]
    "Satisfactory",   # 1: (50, 100]
    "Moderate",       # 2: (100, 200]
    "Poor",           # 3: (200, 300]
    "Very Poor",      # 4: (300, 400]
    "Severe",         # 5: (400, 500]
]

CATEGORY_TO_INT = {cat: i for i, cat in enumerate(AQI_CATEGORIES)}
INT_TO_CATEGORY = {i: cat for i, cat in enumerate(AQI_CATEGORIES)}

TARGET_COLUMN_CAT = "target_aqi_overpass_category"
TARGET_COLUMN_CONT = "target_aqi_overpass"
FOLD_COLUMN = "station_cv_fold"
STATION_ID_COLUMN = "station_id"

# Canonical 46 Predictor Features
def load_canonical_features(base_dir: pathlib.Path = BASE_DIR) -> List[str]:
    """Load the canonical 46 features from frozen feature metadata."""
    meta_path = base_dir / "data" / "processed" / "train_ready" / "feature_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("feature_allowlist", [])
    raise FileNotFoundError(f"Feature metadata not found at {meta_path}")


@dataclass
class ModelHyperparameters:
    """Hyperparameter container for CP4 models."""
    model_name: str
    seed: int = DEFAULT_RANDOM_SEED
    params: Dict[str, Any] = field(default_factory=dict)


def get_default_rf_params(seed: int = DEFAULT_RANDOM_SEED) -> Dict[str, Any]:
    """Default Random Forest hyperparameters optimized for speed and generalization."""
    return {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": -1,
    }


def get_default_hgb_params(seed: int = DEFAULT_RANDOM_SEED) -> Dict[str, Any]:
    """Default HistGradientBoosting hyperparameters (LightGBM-inspired, native NaNs)."""
    return {
        "max_iter": 150,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "class_weight": "balanced",
        "random_state": seed,
    }


class PipelineFactory:
    """Factory to instantiate fold-isolated machine learning pipelines."""

    @staticmethod
    def create_random_forest_pipeline(
        params: Optional[Dict[str, Any]] = None,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> Pipeline:
        """
        Creates Random Forest pipeline with fold-isolated median imputation.
        Standard RF requires finite inputs, so SimpleImputer is fitted inside the fold.
        """
        rf_params = params or get_default_rf_params(seed)
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(**rf_params)),
        ])
        return pipeline

    @staticmethod
    def create_hist_gradient_boosting_pipeline(
        params: Optional[Dict[str, Any]] = None,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> Pipeline:
        """
        Creates HistGradientBoosting pipeline.
        Natively handles missing values (NaNs) without imputation, exactly like LightGBM.
        """
        hgb_params = params or get_default_hgb_params(seed)
        pipeline = Pipeline([
            ("classifier", HistGradientBoostingClassifier(**hgb_params)),
        ])
        return pipeline

    @classmethod
    def create_model_pipeline(
        cls,
        model_type: str,
        params: Optional[Dict[str, Any]] = None,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> Pipeline:
        """Dispatch model pipeline creation."""
        model_type_clean = model_type.lower().strip()
        if model_type_clean in ["rf", "random_forest", "randomforest"]:
            return cls.create_random_forest_pipeline(params, seed)
        elif model_type_clean in ["hgb", "hist_gradient_boosting", "histgb", "gradient_boosting", "lightgbm_alternative"]:
            return cls.create_hist_gradient_boosting_pipeline(params, seed)
        else:
            raise ValueError(f"Unsupported model type: {model_type}. Supported: 'rf', 'hgb'")


def calculate_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: List[str] = AQI_CATEGORIES,
) -> Dict[str, Any]:
    """
    Calculate comprehensive multiclass evaluation metrics.
    Includes overall accuracy, balanced accuracy, macro/weighted F1,
    per-class precision, recall, F1, and confusion matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Compute overall metrics
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class metrics
    per_class_p = precision_score(y_true, y_pred, average=None, labels=range(len(class_labels)), zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=range(len(class_labels)), zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=range(len(class_labels)), zero_division=0)

    per_class_dict = {}
    for idx, label in enumerate(class_labels):
        support = int(np.sum(y_true == idx))
        per_class_dict[label] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1_score": float(per_class_f1[idx]),
            "support": support,
        }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_labels))).tolist()

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class_dict,
        "confusion_matrix": cm,
        "class_labels": class_labels,
    }


def verify_feature_isolation(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[bool, List[str]]:
    """
    Verify that feature columns contain zero ground target or station metadata columns.
    Returns (is_clean, leaked_columns).
    """
    forbidden_tokens = ["target", "aqi", "station_id", "station_name", "idw", "fold", "block", "buffer"]
    leaked = []
    for col in feature_cols:
        for token in forbidden_tokens:
            if token in col.lower():
                leaked.append(col)
                break
    return (len(leaked) == 0, leaked)
