from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.data.colleges import ensure_college_jds_in_db
from app.db.session import get_db
from app.schemas.assessment import (
    AssessmentAnswerSubmission,
    AssessmentEvaluationResponse,
    AssessmentQuestionsResponse,
)
from app.services.assessment_service import AssessmentService

router = APIRouter(prefix="/assessment", tags=["assessment"])
logger = logging.getLogger(__name__)


@router.get("/colleges")
def get_colleges(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Get the 4 college profiles and their corresponding JD IDs (ensured in DB)."""
    return ensure_college_jds_in_db(db)


@router.get("/questions", response_model=AssessmentQuestionsResponse)
def get_assessment_questions(
    job_id: UUID = Query(..., description="Job description ID"),
    resume_id: UUID | None = Query(None, description="Optional resume ID"),
    db: Session = Depends(get_db),
) -> AssessmentQuestionsResponse:
    """Retrieve skill-tailored MCQ questions for the candidate assessment."""
    service = AssessmentService()
    return service.get_questions_for_assessment(db, job_id=job_id, resume_id=resume_id)


@router.post("/evaluate", response_model=AssessmentEvaluationResponse)
def evaluate_assessment(
    submission: AssessmentAnswerSubmission,
) -> AssessmentEvaluationResponse:
    """Evaluate candidate answers deterministically and return skill-wise and overall scores."""
    service = AssessmentService()
    return service.evaluate(submission.answers)

