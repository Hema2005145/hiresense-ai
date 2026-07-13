from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.dependencies import get_settings
from app.schemas.job_description import JobDescriptionUploadResponse
from app.services.job_description_service import JobDescriptionService

router = APIRouter(tags=["job_descriptions"])


@router.post("/job_descriptions/upload", response_model=JobDescriptionUploadResponse)
def upload_job_description(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
) -> JobDescriptionUploadResponse:
    service = JobDescriptionService(settings=settings)
    return service.upload_job_description(file, db)
