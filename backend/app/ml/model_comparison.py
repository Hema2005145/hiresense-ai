"""Reproducible five-model training and evaluation pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from app.ml.dataset import DatasetProvider, SyntheticDatasetProvider
from app.ml.feature_engineering import FeatureExtractor

logger = logging.getLogger(__name__)

MODEL_NAMES = ("random_forest", "xgboost", "lightgbm", "catboost", "svm")
MODEL_LABELS = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "svm": "SVM",
}
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "data" / "ml_comparison"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def _pipeline(model_name: str, positive_weight: float) -> tuple[Pipeline, dict[str, list[Any]]]:
    if model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced",
            n_jobs=1,
        )
        parameters = {
            "classifier__n_estimators": [100, 150],
            "classifier__max_depth": [None, 12],
        }
    elif model_name == "xgboost":
        classifier = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            scale_pos_weight=positive_weight, random_state=RANDOM_STATE,
            n_jobs=1, eval_metric="logloss", verbosity=0,
        )
        parameters = {
            "classifier__n_estimators": [80, 120],
            "classifier__max_depth": [3, 4],
            "classifier__learning_rate": [0.05, 0.1],
        }
    elif model_name == "lightgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed. Install it with `pip install lightgbm`.")
        classifier = LGBMClassifier(
            n_estimators=100, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=1, verbosity=-1,
        )
        parameters = {
            "classifier__n_estimators": [80, 120],
            "classifier__num_leaves": [15, 31],
            "classifier__learning_rate": [0.05, 0.1],
        }
    elif model_name == "catboost":
        if CatBoostClassifier is None:
            raise ImportError("catboost is not installed. Install it with `pip install catboost`.")
        classifier = CatBoostClassifier(
            iterations=100, depth=4, learning_rate=0.1,
            auto_class_weights="Balanced", random_seed=RANDOM_STATE,
            thread_count=1, verbose=False, allow_writing_files=False,
        )
        parameters = {
            "classifier__iterations": [80, 120],
            "classifier__depth": [4, 6],
            "classifier__learning_rate": [0.05, 0.1],
        }
    elif model_name == "svm":
        classifier = SVC(
            C=1.0, kernel="rbf", probability=True, class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        parameters = {
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__gamma": ["scale", "auto"],
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if model_name == "svm":
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps), parameters


def _positive_probability(estimator: Pipeline, features: pd.DataFrame) -> np.ndarray:
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model has no positive (shortlisted) class.")
    return estimator.predict_proba(features)[:, classes.index(1)]


def _evaluate(
    estimator: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, Any]:
    predictions = estimator.predict(X_test)
    probabilities = _positive_probability(estimator, X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0,
    )
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "roc_curve": {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
            "thresholds": [
                float(value) if np.isfinite(value) else None for value in thresholds
            ],
        },
        "test_samples": int(len(y_test)),
    }
    return metrics


def _write_plots(report: dict[str, Any], output_dir: Path) -> None:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    names = list(report["models"])
    labels = [MODEL_LABELS[name] for name in names]
    metrics = report["models"]

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, [metrics[name]["accuracy"] for name in names], color="#4f6ef2")
    axis.set(title="Accuracy by model", ylabel="Accuracy", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(plots_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names))
    width = 0.24
    for offset, key, label, color in [
        (-width, "precision", "Precision", "#4f6ef2"),
        (0, "recall", "Recall", "#19a974"),
        (width, "f1_score", "F1-score", "#f5a623"),
    ]:
        axis.bar(x + offset, [metrics[name][key] for name in names], width, label=label, color=color)
    axis.set(title="Precision, recall, and F1-score", ylabel="Score", ylim=(0, 1))
    axis.set_xticks(x, labels, rotation=15)
    axis.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "precision_recall_f1_comparison.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    for name in names:
        curve = metrics[name]["roc_curve"]
        axis.plot(
            curve["false_positive_rate"], curve["true_positive_rate"],
            label=f'{MODEL_LABELS[name]} (AUC={metrics[name]["roc_auc"]:.3f})',
        )
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    for name in names:
        matrix = np.asarray(metrics[name]["confusion_matrix"])
        fig, axis = plt.subplots(figsize=(4.5, 4))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(
            title=f"{MODEL_LABELS[name]} confusion matrix",
            xlabel="Predicted label", ylabel="Actual label",
            xticks=[0, 1], yticks=[0, 1],
        )
        axis.set_xticklabels(["Not shortlisted", "Shortlisted"], rotation=15, ha="right")
        axis.set_yticklabels(["Not shortlisted", "Shortlisted"])
        for row in range(2):
            for col in range(2):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
        fig.colorbar(image, ax=axis, fraction=0.046)
        fig.tight_layout()
        fig.savefig(plots_dir / f"confusion_matrix_{name}.png", dpi=150)
        plt.close(fig)

def train_and_evaluate_models(
    dataset_provider: DatasetProvider | None = None,
    *,
    artifact_dir: str | Path = ARTIFACT_DIR,
    search_iterations: int = 2,
    cv_folds: int = 3,
    generate_plots: bool = True,
    generate_shap: bool = True,
) -> dict[str, Any]:
    """Train and evaluate all classifiers with one stratified holdout split.

    Hyperparameter selection and cross-validation use training data only. The
    test partition is held out until the final metrics and explanations.
    """
    from app.ml.explainability import explain_global_importance, save_shap_background

    provider = dataset_provider or SyntheticDatasetProvider(num_samples=500)
    frame = provider.load()
    feature_columns = FeatureExtractor.FEATURE_COLUMNS
    missing_columns = sorted(set(feature_columns + ["shortlisted"]) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if frame.empty or frame["shortlisted"].isna().any():
        raise ValueError("Dataset must contain rows and non-missing target labels.")

    X = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(frame["shortlisted"], errors="raise")
    if set(y.unique()) != {0, 1}:
        raise ValueError("The shortlisted target must contain both binary labels 0 and 1.")
    y = y.astype(int)
    if y.value_counts().min() < cv_folds:
        raise ValueError("Each target class must have at least cv_folds samples.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    class_counts = y_train.value_counts()
    positive_weight = float(class_counts[0] / class_counts[1])
    output_dir = Path(artifact_dir)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    joblib.dump(feature_columns, output_dir / "feature_columns.joblib")

    report: dict[str, Any] = {
        "experiment": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "n_features": len(feature_columns),
            "feature_columns": feature_columns,
            "positive_label": 1,
            "tuning": {
                "method": "RandomizedSearchCV",
                "iterations": search_iterations,
                "scoring": "f1",
                "cv_folds": cv_folds,
                "seed": RANDOM_STATE,
                "search_scope": "training partition only",
            },
            "dataset_provider": type(provider).__name__,
            "synthetic_data_limitation": (
                "Synthetic labels are generated from a hand-authored scoring rule; "
                "these results do not establish real-world recruitment accuracy."
                if isinstance(provider, SyntheticDatasetProvider) else None
            ),
        },
        "models": {},
    }
    shap_background = X_train.sample(
        n=min(20, len(X_train)), random_state=RANDOM_STATE,
    )
    if generate_shap:
        save_shap_background(shap_background, output_dir)

    for name in MODEL_NAMES:
        logger.info("Tuning and fitting %s", name)
        pipeline, parameters = _pipeline(name, positive_weight)
        search = RandomizedSearchCV(
            pipeline,
            parameters,
            n_iter=search_iterations,
            scoring="f1",
            cv=folds,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        model_path = model_dir / f"{name}.joblib"
        preprocessor_path = model_dir / f"{name}_preprocessor.joblib"
        joblib.dump(fitted, model_path)
        joblib.dump(fitted[:-1], preprocessor_path)

        metrics = _evaluate(fitted, X_test, y_test)
        scores = cross_validate(
            fitted,
            X_train,
            y_train,
            cv=folds,
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc",
            },
            n_jobs=1,
            error_score="raise",
        )
        metrics["cross_validation"] = {
            metric: {
                "mean": float(np.mean(scores[f"test_{metric}"])),
                "std": float(np.std(scores[f"test_{metric}"])),
            }
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
        }
        metrics["best_parameters"] = search.best_params_
        metrics["best_training_cv_f1"] = float(search.best_score_)
        metrics["model_file"] = f"models/{name}.joblib"
        metrics["preprocessor_file"] = f"models/{name}_preprocessor.joblib"

        if generate_shap:
            importance = explain_global_importance(
                name, fitted, X_train, X_test, feature_columns,
                output_dir / "plots", background=shap_background,
            )
            metrics["shap_feature_importance"] = importance
        report["models"][name] = metrics

    if generate_plots:
        _write_plots(report, output_dir)
    with (output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    rows = []
    for name in MODEL_NAMES:
        item = report["models"][name]
        rows.append({
            "model": name,
            "model_label": MODEL_LABELS[name],
            **{metric: item[metric] for metric in (
                "accuracy", "precision", "recall", "f1_score", "roc_auc", "brier_score",
            )},
            **{
                f"cv_{metric}_{stat}": item["cross_validation"][metric][stat]
                for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
                for stat in ("mean", "std")
            },
        })
    pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False)
    logger.info("Saved model comparison artifacts to %s", output_dir)
    return report


def load_comparison_model(model_name: str) -> Pipeline:
    """Load a trained comparison model, reporting missing artifacts clearly."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model selection: {model_name}")
    path = ARTIFACT_DIR / "models" / f"{model_name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"{MODEL_LABELS[model_name]} model is not trained. "
            "Run `python -m app.ml.model_comparison` first."
        )
    return joblib.load(path)


def load_comparison_results() -> dict[str, Any]:
    """Load the structured experiment report."""
    path = ARTIFACT_DIR / "results.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Model comparison results are unavailable. "
            "Run `python -m app.ml.model_comparison` first."
        )
    with path.open(encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_and_evaluate_models()
