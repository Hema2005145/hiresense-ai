"""SHAP explanations for fitted HireSense classifiers."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


FEATURE_LABELS = {
    "ats_score": "ATS score",
    "skill_match": "Skill match",
    "experience_match": "Experience match",
    "education_match": "Education match",
    "keyword_match": "Keyword match",
    "completeness": "Resume completeness",
    "num_projects": "Project count",
    "num_skills": "Skill count",
    "has_certifications": "Certifications",
    "overall_assessment_score": "Assessment score",
    "assessment_skill_average": "Assessment skill average",
    "assessment_skill_min": "Lowest assessment skill score",
    "assessment_skill_max": "Highest assessment skill score",
}


def _positive_class_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        if len(values) < 2:
            raise ValueError("SHAP did not return contributions for the positive class.")
        values = values[1]
    array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[-1] < 2:
            raise ValueError("SHAP did not return a positive-class output.")
        array = array[:, :, 1]
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {array.shape}")
    return array


def _explainer(model_name: str, pipeline: Any, background: pd.DataFrame, columns: list[str]):
    import shap

    preprocessor = pipeline[:-1]
    estimator = pipeline.named_steps["classifier"]
    transformed_background = preprocessor.transform(background)
    if model_name == "svm":
        positive_index = list(estimator.classes_).index(1)
        return shap.KernelExplainer(
            lambda values: estimator.predict_proba(values)[:, positive_index],
            transformed_background,
            feature_names=columns,
        )
    return shap.TreeExplainer(
        estimator,
        data=transformed_background,
        feature_perturbation="interventional",
        model_output="probability",
        feature_names=columns,
    )


def _calculate_values(
    explainer: Any, samples: np.ndarray, model_name: str
) -> tuple[np.ndarray, float]:
    if model_name == "svm":
        raw_values = explainer.shap_values(
            samples,
            nsamples=min(2 ** samples.shape[1], 8192),
            l1_reg=0.0,
        )
    else:
        raw_values = explainer.shap_values(samples)
    values = _positive_class_values(raw_values)
    expected = explainer.expected_value
    expected_array = np.asarray(expected)
    base_value = float(expected_array.reshape(-1)[1] if expected_array.size > 1 else expected_array.item())
    return values, base_value


def _candidate_summary(contributions: list[dict[str, Any]]) -> str:
    positive = [
        item for item in contributions if item["shap_value"] > 0
    ][:3]
    negative = [
        item for item in contributions if item["shap_value"] < 0
    ][:3]

    def describe(items: list[dict[str, Any]]) -> str:
        return ", ".join(
            f'{item["feature_label"]} ({item["shap_value"]:+.4f})'
            for item in items
        )

    if positive and negative:
        return (
            f"Shortlisting probability was most supported by {describe(positive)}. "
            f"The strongest factors reducing it were {describe(negative)}."
        )
    if positive:
        return (
            f"Shortlisting probability was most supported by {describe(positive)}. "
            "No feature had a negative SHAP contribution for this prediction."
        )
    if negative:
        return (
            f"The strongest factors reducing shortlisting probability were "
            f"{describe(negative)}. No feature had a positive SHAP contribution "
            "for this prediction."
        )
    return "No feature changed the model's shortlisted-class probability from its baseline."


def _waterfall_data_uri(
    values: np.ndarray,
    base_value: float,
    features: pd.DataFrame,
    feature_names: list[str],
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import shap
    from matplotlib import pyplot as plt

    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=features.iloc[0].to_numpy(dtype=float),
        feature_names=[FEATURE_LABELS.get(name, name) for name in feature_names],
    )
    shap.plots.waterfall(explanation, max_display=len(feature_names), show=False)
    figure = plt.gcf()
    figure.set_size_inches(11, max(5, len(feature_names) * 0.38))
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def explain_global_importance(
    model_name: str,
    pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_columns: list[str],
    plots_dir: str | Path,
    *,
    background: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Measure mean absolute SHAP impact on held-out examples."""
    background = background if background is not None else X_train.sample(
        n=min(20, len(X_train)), random_state=42,
    )
    samples = X_test.iloc[:min(50, len(X_test))]
    explainer = _explainer(model_name, pipeline, background, feature_columns)
    transformed_samples = pipeline[:-1].transform(samples)
    values, _ = _calculate_values(explainer, transformed_samples, model_name)
    importance = np.mean(np.abs(values), axis=0)
    result = [
        {"feature": feature, "mean_absolute_shap": float(score)}
        for feature, score in zip(feature_columns, importance)
    ]
    result.sort(key=lambda item: item["mean_absolute_shap"], reverse=True)

    import shap
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        values,
        transformed_samples,
        feature_names=feature_columns,
        plot_type="bar",
        show=False,
        max_display=len(feature_columns),
    )
    plt.tight_layout()
    path = Path(plots_dir)
    path.mkdir(parents=True, exist_ok=True)
    plt.savefig(path / f"shap_feature_importance_{model_name}.png", dpi=150)
    plt.close()
    return result


def explain_candidate(
    model_name: str,
    pipeline: Any,
    features: pd.DataFrame,
    *,
    artifact_dir: str | Path | None = None,
    prediction_probability: float | None = None,
) -> dict[str, Any]:
    """Explain one candidate using the selected fitted model and training background."""
    from app.ml.model_comparison import ARTIFACT_DIR, MODEL_NAMES

    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model selection: {model_name}")
    if artifact_dir is None:
        artifact_dir = ARTIFACT_DIR
    background_path = Path(artifact_dir) / "shap_background.joblib"
    if not background_path.is_file():
        raise FileNotFoundError("SHAP background data is unavailable; retrain the models.")
    background: pd.DataFrame = joblib.load(background_path)
    columns = list(features.columns)
    explainer = _explainer(model_name, pipeline, background, columns)
    transformed = pipeline[:-1].transform(features)
    values, base_value = _calculate_values(explainer, transformed, model_name)
    row_values = values[0]
    reconstructed_output = float(base_value + row_values.sum())
    if prediction_probability is not None and not np.isclose(
        reconstructed_output, prediction_probability, atol=1e-5, rtol=1e-5,
    ):
        raise ValueError(
            "SHAP contributions do not reconstruct the selected model's "
            f"shortlisting probability (error={abs(reconstructed_output - prediction_probability):.8f})."
        )
    contributions = [
        {
            "feature_name": feature,
            "feature_label": FEATURE_LABELS.get(feature, feature),
            "feature_value": float(features.iloc[0][feature]),
            "shap_value": float(value),
            "direction": (
                "supports_shortlisting" if value > 0
                else "reduces_shortlisting" if value < 0
                else "neutral"
            ),
        }
        for feature, value in zip(columns, row_values)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return {
        "method": "KernelSHAP" if model_name == "svm" else "TreeSHAP",
        "output_scale": "shortlisting probability",
        "base_value": base_value,
        "final_output": (
            prediction_probability
            if prediction_probability is not None else reconstructed_output
        ),
        "reconstructed_output": reconstructed_output,
        "reconstruction_error": (
            abs(reconstructed_output - prediction_probability)
            if prediction_probability is not None else 0.0
        ),
        "summary": _candidate_summary(contributions),
        "feature_contributions": contributions,
        "waterfall_plot": _waterfall_data_uri(
            row_values, base_value, features, columns,
        ),
    }


def save_shap_background(background: pd.DataFrame, artifact_dir: str | Path) -> None:
    """Persist only a small, identifier-free feature sample for SVM KernelSHAP."""
    joblib.dump(background, Path(artifact_dir) / "shap_background.joblib")
