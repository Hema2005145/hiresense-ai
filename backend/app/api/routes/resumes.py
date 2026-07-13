from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.dependencies import get_settings
from app.schemas.resume import ResumeUploadResponse
from app.services.resume_service import ResumeService

router = APIRouter(tags=["resumes"])


@router.post("/resumes/upload", response_model=ResumeUploadResponse)
def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
) -> ResumeUploadResponse:
    service = ResumeService(settings=settings)
    return service.upload_resume(file, db)
