"""
Prediction service for ML-based candidate shortlisting.

Loads the trained Random Forest model and feature column metadata from
disk, extracts features from ATS analysis results using the
`FeatureExtractor`, and returns a shortlisting prediction with
probability score.

This service follows the same pattern as `ATSAnalysisService` and
`MatchingService` — constructed with dependencies, called with
resume/JD data, returns a response schema.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.exceptions import ExternalServiceError, NotFoundError
from app.ml.feature_engineering import FeatureExtractor
from app.ml.model import load_model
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
    ) -> PredictionResponse:
        """Run the shortlisting prediction.

        Args:
            resume_data: Parsed resume dictionary (from ResumeParser).
            ats_result: ATS analysis result dictionary (from
                        ATSAnalysisService.analyze, dict-ified).

        Returns:
            PredictionResponse with prediction label and probability.
        """
        self._ensure_model_loaded()

        # Transform to feature vector using saved column order
        X: pd.DataFrame = self._extractor.transform_single(resume_data, ats_result)

        # Predict
        prediction = self._model.predict(X)[0]
        probability = float(self._model.predict_proba(X)[0, 1])

        label = SHORTLISTED_LABEL if prediction == 1 else NOT_SHORTLISTED_LABEL

        logger.info(
            "Prediction: %s (probability=%.4f)",
            label,
            probability,
        )

        return PredictionResponse(
            prediction=label,
            probability=round(probability, 4),
        )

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