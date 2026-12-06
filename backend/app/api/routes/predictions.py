"""
REST endpoint for ML-based candidate shortlisting prediction.

POST /api/v1/predict

Takes a resume_id and job_id, runs ATS analysis, then feeds the
results into the ML model to predict shortlisting likelihood.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.exceptions import ModelNotTrainedError
from app.db.session import get_db
from app.dependencies import get_settings
from app.ml.model_comparison import (
    ARTIFACT_DIR,
    MODEL_LABELS,
    MODEL_NAMES,
    load_comparison_results,
)
from app.ml.model import MODEL_PATH
from app.repositories.job_description_repository import JobDescriptionRepository
from app.repositories.resume_repository import ResumeRepository
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.ats_analysis_service import ATSAnalysisService
from app.services.prediction_service import PredictionService
from app.services.resume_parser import ResumeParser

router = APIRouter(tags=["predictions"])
logger = logging.getLogger(__name__)


@router.get("/models")
def list_prediction_models() -> dict:
    """List supported models and whether each has a trained artifact."""
    model_dir = ARTIFACT_DIR / "models"
    return {
        "legacy_random_forest_available": MODEL_PATH.is_file(),
        "models": [
            {
                "name": name,
                "label": MODEL_LABELS[name],
                "available": (model_dir / f"{name}.joblib").is_file(),
            }
            for name in MODEL_NAMES
        ]
    }


@router.get("/models/comparison")
def get_model_comparison() -> dict:
    """Return holdout evaluation, cross-validation, and chart data."""
    try:
        return load_comparison_results()
    except FileNotFoundError as exc:
        raise ModelNotTrainedError(str(exc)) from exc


@router.get("/models/comparison/export")
def export_model_comparison() -> FileResponse:
    """Download the structured metric comparison as CSV."""
    path = ARTIFACT_DIR / "comparison.csv"
    if not path.is_file():
        raise ModelNotTrainedError(
            "Model comparison export is unavailable. "
            "Run `python -m app.ml.model_comparison` first."
        )
    return FileResponse(
        path=path,
        media_type="text/csv",
        filename="hiresense_model_comparison.csv",
    )


@router.post("/predict", response_model=PredictionResponse)
def predict_shortlisting(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
) -> PredictionResponse:
    """Predict whether a candidate is likely to be shortlisted.

    1. Fetches the resume and job description from the database.
    2. Parses the resume to extract structured data.
    3. Runs ATS analysis to get scoring breakdown.
    4. Feeds features into the trained ML model.
    5. Returns prediction label and probability.
    """
    # Fetch resume & JD data
    resume_repo = ResumeRepository()
    jd_repo = JobDescriptionRepository()

    resume = resume_repo.get_by_id(db, payload.resume_id)
    if resume is None:
        from app.core.exceptions import NotFoundError
        raise NotFoundError("Resume not found.", details={"resume_id": str(payload.resume_id)})

    job_description = jd_repo.get_by_id(db, payload.job_id)
    if job_description is None:
        from app.core.exceptions import NotFoundError
        raise NotFoundError(
            "Job description not found.", details={"job_id": str(payload.job_id)}
        )

    # Parse resume
    resume_parser = ResumeParser()
    resume_data = resume_parser.parse(resume.text)

    # Run ATS analysis
    ats_service = ATSAnalysisService(settings=settings)
    ats_result = ats_service.analyze(db, resume_id=payload.resume_id, job_id=payload.job_id)

    # Convert ATS result to dict for the feature extractor
    ats_dict = ats_result.model_dump()

    # Run prediction
    prediction_service = PredictionService()
    return prediction_service.predict(
        resume_data,
        ats_dict,
        assessment_score=payload.assessment_score,
        assessment_skill_scores=payload.assessment_skill_scores,
        model_name=payload.model_name,
        include_explanation=payload.include_explanation,
        candidate_id=str(payload.resume_id),
        candidate_name=resume_data.get("name") or getattr(resume, "filename", None) or "Candidate",
    )
