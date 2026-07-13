from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.dependencies import get_settings
from app.schemas.match import MatchScoreResponse
from app.services.matching_service import MatchingService

router = APIRouter(tags=["matches"])


@router.get(
    "/matches/resumes/{resume_id}/job-descriptions/{job_id}",
    response_model=MatchScoreResponse,
)
def match_resume_to_job_description(
    resume_id: UUID,
    job_id: UUID,
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
) -> MatchScoreResponse:
    service = MatchingService(settings=settings)
    return service.match_resume_to_job(db, resume_id=resume_id, job_id=job_id)
