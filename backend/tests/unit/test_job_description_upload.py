from __future__ import annotations

import io
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import job_description  # noqa: F401
from app.models.base import Base
from app.services.job_description_service import JobDescriptionService


def test_upload_job_description_parses_txt_and_saves_file(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = Session(bind=engine)

    try:
        settings = Settings(
            debug=False,
            upload_dir=str(tmp_path),
            max_upload_size_mb=10,
        )
        service = JobDescriptionService(settings=settings)
        text = """Job Title: AI Engineer
Company: HireSense

Required Skills
Python, FastAPI, SQL

Responsibilities
Build interview assistant APIs"""

        upload_file = UploadFile(
            filename="job-description.txt",
            file=io.BytesIO(text.encode("utf-8")),
        )

        result = service.upload_job_description(upload_file, db=session)

        assert result.status == "success"
        assert result.filename.endswith(".txt")
        assert "AI Engineer" in result.text
        assert result.parsed_data["job_title"] == "AI Engineer"
        assert result.parsed_data["company_name"] == "HireSense"
        assert "Python" in result.parsed_data["required_skills"]
        assert (tmp_path / result.filename).exists()
    finally:
        session.close()
