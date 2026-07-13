"""
ML model training pipeline for candidate shortlisting.

This module is a standalone script that:
  1. Accepts any `DatasetProvider` to load training data.
  2. Trains a `RandomForestClassifier`.
  3. Evaluates the model and saves metrics to a JSON report.
  4. Persists the trained model (joblib) and feature columns (JSON).

Run it:
    python -m app.ml.model

The pipeline is decoupled from the data source — it receives a
`DatasetProvider` via dependency injection, never instantiating a
concrete provider itself. This makes it trivial to swap synthetic
data for real CSV/database data later.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from app.ml.dataset import DatasetProvider, SyntheticDatasetProvider
from app.ml.feature_engineering import FeatureExtractor

logger = logging.getLogger(__name__)

# ── Paths (relative to the backend/ directory) ──────────────────────
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data"
MODEL_PATH = MODEL_DIR / "trained_model.joblib"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"
METRICS_PATH = MODEL_DIR / "training_metrics.json"

# Training hyperparameters
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_ESTIMATORS = 100


def train_pipeline(dataset_provider: DatasetProvider | None = None) -> dict:
    """Run the full training pipeline.

    Args:
        dataset_provider: Any `DatasetProvider` implementation. Defaults
                          to `SyntheticDatasetProvider` with 500 samples.

    Returns:
        A dict of evaluation metrics.
    """
    if dataset_provider is None:
        dataset_provider = SyntheticDatasetProvider(num_samples=500)

    logger.info("Starting ML training pipeline...")

    # 1. Load dataset
    df: pd.DataFrame = dataset_provider.load()
    logger.info("Dataset shape: %s", df.shape)

    # 2. Separate features and target
    extractor = FeatureExtractor()
    feature_cols = [col for col in extractor.columns if col in df.columns]
    missing = set(extractor.columns) - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required feature columns: {sorted(missing)}"
        )

    X = df[feature_cols]
    y = df["shortlisted"]

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        "Train size: %d, Test size: %d",
        len(X_train),
        len(X_test),
    )

    # 4. Train Random Forest
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    logger.info("Model training completed.")

    # 5. Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_samples": int(len(X_test)),
        "train_samples": int(len(X_train)),
        "n_features": int(X.shape[1]),
        "feature_columns": feature_cols,
    }
    logger.info("Evaluation metrics: %s", metrics)

    # 6. Persist artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    extractor.save_columns(FEATURE_COLUMNS_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", METRICS_PATH)

    return metrics


def load_model() -> RandomForestClassifier:
    """Load the trained model from disk.

    Returns:
        The deserialized RandomForestClassifier.

    Raises:
        FileNotFoundError: If the model file does not exist (run
                           `python -m app.ml.model` first).
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            f"Run `python -m app.ml.model` to train it first."
        )
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    """Load the training metrics JSON report.

    Returns:
        The metrics dict, or an empty dict if the file doesn't exist.
    """
    if not METRICS_PATH.exists():
        logger.warning("Training metrics not found at %s", METRICS_PATH)
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    metrics = train_pipeline()
    print("\n=== Training Complete ===")
    for key, value in metrics.items():
        print(f"  {key}: {value}")