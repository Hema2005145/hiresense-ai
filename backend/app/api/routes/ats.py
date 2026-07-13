from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.dependencies import get_settings
from app.schemas.ats import ATSAnalysisRequest, ATSAnalysisResponse
from app.services.ats_analysis_service import ATSAnalysisService

router = APIRouter(tags=["ats"])


@router.post("/ats/analyze", response_model=ATSAnalysisResponse)
def analyze_resume_for_ats(
    payload: ATSAnalysisRequest,
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
) -> ATSAnalysisResponse:
    service = ATSAnalysisService(settings=settings)
    return service.analyze(db, resume_id=payload.resume_id, job_id=payload.job_id)
