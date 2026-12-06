"""
Prediction service for ML-based candidate shortlisting.

Loads the legacy Random Forest model for backward-compatible requests or
a selected comparison model, extracts the existing ATS/resume features,
and returns a shortlisting prediction with probability and optional SHAP
explanations.

This service follows the same pattern as `ATSAnalysisService` and
`MatchingService` — constructed with dependencies, called with
resume/JD data, returns a response schema.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.core.exceptions import (
    ExternalServiceError,
    ModelNotTrainedError,
    ValidationFailedError,
)
from app.ml.feature_engineering import FeatureExtractor
from app.ml.model import load_model
from app.ml.model_comparison import (
    MODEL_NAMES,
    load_comparison_model,
    load_comparison_results,
)
from app.schemas.prediction import PredictionResponse
from app.services.ats_analysis_service import ATSAnalysisService
from app.services.job_description_parser import JobDescriptionParser
from app.services.resume_parser import ResumeParser

logger = logging.getLogger(__name__)

# Paths (must match what model.py writes to)
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"

SHORTLISTED_LABEL = "Likely Shortlisted"
NOT_SHORTLISTED_LABEL = "Not Likely Shortlisted"


class PredictionService:
    """Predicts whether a candidate is likely to be shortlisted.

    Usage:
        service = PredictionService()
        result = service.predict(resume_data, ats_result)
    """

    def __init__(
        self,
        resume_parser: ResumeParser | None = None,
        job_description_parser: JobDescriptionParser | None = None,
        ats_service: ATSAnalysisService | None = None,
    ) -> None:
        self._model: Any = None
        self._extractor = FeatureExtractor()
        self._model_loaded = False
        self.resume_parser = resume_parser or ResumeParser()
        self.job_description_parser = job_description_parser or JobDescriptionParser()
        self.ats_service = ats_service

    def predict(
        self,
        resume_data: dict[str, Any],
        ats_result: dict[str, Any],
        assessment_score: float | None = None,
        assessment_skill_scores: dict[str, float] | None = None,
        model_name: str | None = None,
        include_explanation: bool = False,
        candidate_id: str | None = None,
        candidate_name: str | None = None,
    ) -> PredictionResponse:
        """Run the shortlisting prediction.

        Args:
            resume_data: Parsed resume dictionary (from ResumeParser).
            ats_result: ATS analysis result dictionary (from
                        ATSAnalysisService.analyze, dict-ified).
            assessment_score: Optional candidate skill assessment score (0-100).
            assessment_skill_scores: Optional skill-wise assessment percentages.
            model_name: Selected comparison model; omitted preserves legacy RF.
            include_explanation: Whether to compute candidate-level SHAP values.
            candidate_id: Resume ID attached to the candidate explanation.
            candidate_name: Parsed candidate name displayed alongside the prediction.

        Returns:
            PredictionResponse with prediction label, probability, and assessment score.
        """
        # Transform to feature vector using saved column order
        X: pd.DataFrame = self._extractor.transform_single(
            resume_data,
            ats_result,
            assessment_score=assessment_score,
            assessment_skill_scores=assessment_skill_scores,
        )

        selected_name = model_name or "random_forest"
        model_metrics = None
        explanation_model = None
        if model_name is None:
            self._ensure_model_loaded()
            selected_model = self._model
            from app.ml.model import load_metrics

            model_metrics = load_metrics() or None
            if include_explanation:
                explanation_model = Pipeline([
                    ("preprocessor", FunctionTransformer(validate=False)),
                    ("classifier", selected_model),
                ])
        else:
            if selected_name not in MODEL_NAMES:
                raise ValidationFailedError(
                    "Unsupported model selection.",
                    details={"model_name": selected_name, "supported_models": list(MODEL_NAMES)},
                )
            try:
                selected_model = self._load_comparison_model(selected_name)
                report = load_comparison_results()
                model_metrics = report["models"][selected_name]
            except FileNotFoundError as exc:
                raise ModelNotTrainedError(str(exc)) from exc
            except Exception as exc:
                logger.exception("Failed to load comparison model %s", selected_name)
                raise ExternalServiceError(
                    f"Failed to load {selected_name} model: {exc}"
                ) from exc

        prediction = selected_model.predict(X)[0]
        classes = list(selected_model.classes_)
        if 1 not in classes:
            raise ExternalServiceError(
                f"The {selected_name} model does not contain a shortlisted class."
            )
        probability = float(selected_model.predict_proba(X)[0, classes.index(1)])
        explanation = None
        if include_explanation:
            try:
                from app.ml.explainability import explain_candidate

                explanation = explain_candidate(
                    selected_name,
                    explanation_model or selected_model,
                    X,
                    prediction_probability=probability,
                )
            except FileNotFoundError as exc:
                raise ModelNotTrainedError(str(exc)) from exc
            except Exception as exc:
                logger.exception("Failed to explain prediction with %s", selected_name)
                raise ExternalServiceError(
                    f"Failed to generate SHAP explanation: {exc}"
                ) from exc

        label = SHORTLISTED_LABEL if prediction == 1 else NOT_SHORTLISTED_LABEL

        logger.info(
            "Prediction: %s (probability=%.4f, assessment_score=%s)",
            label,
            probability,
            assessment_score,
        )

        return PredictionResponse(
            prediction=label,
            probability=round(probability, 4),
            assessment_score=assessment_score,
            assessment_skill_scores=assessment_skill_scores,
            model_name=selected_name,
            model_metrics=model_metrics,
            explanation=explanation,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
        )

    @staticmethod
    def _load_comparison_model(model_name: str) -> Any:
        return load_comparison_model(model_name)

    def _ensure_model_loaded(self) -> None:
        """Lazy-load the model and feature columns on first use."""
        if self._model_loaded:
            return

        try:
            self._model = load_model()
            # Load and validate feature columns
            if FEATURE_COLUMNS_PATH.exists():
                self._extractor.load_columns(FEATURE_COLUMNS_PATH)
            self._model_loaded = True
            logger.info("Prediction model loaded successfully.")
        except FileNotFoundError:
            raise ExternalServiceError(
                "ML model not found. Run `python -m app.ml.model` to train it first.",
                details={"model_path": str(MODEL_DIR)},
            )
        except Exception as exc:
            logger.exception("Failed to load prediction model")
            raise ExternalServiceError(
                f"Failed to load ML model: {exc}"
            ) from exc
