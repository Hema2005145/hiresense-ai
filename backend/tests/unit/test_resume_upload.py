from __future__ import annotations

import io
from pathlib import Path

import fitz
from fastapi import UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.models.base import Base
from app.models import resume  # noqa: F401
from app.services.resume_service import ResumeService


def test_upload_resume_extracts_text_and_saves_pdf(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = Session(bind=engine)

    try:
        settings = Settings(upload_dir=str(tmp_path), max_upload_size_mb=10)
        service = ResumeService(settings=settings)

        pdf_bytes = io.BytesIO()
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello resume")
        doc.save(pdf_bytes)
        doc.close()
        pdf_bytes.seek(0)

        upload_file = UploadFile(
            filename="sample.pdf",
            file=io.BytesIO(pdf_bytes.getvalue()),
        )

        result = service.upload_resume(upload_file, db=session)

        assert result.status == "success"
        assert result.filename.endswith(".pdf")
        assert result.page_count == 1
        assert "Hello resume" in result.text
        assert (tmp_path / result.filename).exists()
    finally:
        session.close()
