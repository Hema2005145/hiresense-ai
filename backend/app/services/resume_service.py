from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

import fitz
from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import FileTooLargeError, ParsingError, UnsupportedFileTypeError, ValidationFailedError
from app.repositories.resume_repository import ResumeRepository
from app.schemas.resume import ResumeUploadResponse
from app.services.resume_parser import ResumeParser

logger = logging.getLogger(__name__)


class ResumeService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.repository = ResumeRepository()
        self.parser = ResumeParser()

    def upload_resume(self, file: UploadFile, db: Session) -> ResumeUploadResponse:
        if not file.filename:
            raise ValidationFailedError("A filename is required.")

        if not file.filename.lower().endswith(".pdf"):
            logger.warning("Rejected non-PDF upload: %s", file.filename)
            raise UnsupportedFileTypeError("Only PDF files are supported.")

        contents = file.file.read()
        if not contents:
            logger.warning("Rejected empty upload: %s", file.filename)
            raise ValidationFailedError("Uploaded file is empty.")

        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        if len(contents) > max_bytes:
            logger.warning(
                "Rejected oversized upload: %s (%d bytes)",
                file.filename,
                len(contents),
            )
            raise FileTooLargeError(
                f"File exceeds the {self.settings.max_upload_size_mb} MB limit."
            )

        upload_dir = self._resolve_upload_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)

        stored_name = f"{uuid4()}.pdf"
        storage_path = upload_dir / stored_name
        storage_path.write_bytes(contents)

        page_count, extracted_text = self._extract_pdf_text(contents)
        parsed_data = self.parser.parse(extracted_text)

        resume = self.repository.create(
            db,
            filename=stored_name,
            storage_path=str(storage_path),
            content_type="application/pdf",
            page_count=page_count,
            text=extracted_text,
        )
        db.commit()

        logger.info(
            "Stored resume %s with %d pages at %s",
            resume.id,
            page_count,
            storage_path,
        )

        return ResumeUploadResponse(
            resume_id=str(resume.id),
            filename=stored_name,
            page_count=page_count,
            text=extracted_text,
            status="success",
            parsed_data=parsed_data,
        )

    def _resolve_upload_dir(self) -> Path:
        upload_dir = Path(self.settings.upload_dir)
        if upload_dir.is_absolute():
            return upload_dir
        return Path(__file__).resolve().parents[2] / upload_dir

    def _extract_pdf_text(self, contents: bytes) -> tuple[int, str]:
        try:
            with fitz.open(stream=contents, filetype="pdf") as document:
                page_count = len(document)
                text_chunks = []
                for page in document:
                    extracted = page.get_text("text") or ""
                    if extracted:
                        text_chunks.append(extracted)
                extracted_text = "\n\n".join(text_chunks).strip()
                if not extracted_text:
                    raise ValidationFailedError("The uploaded PDF contains no extractable text.")
                return page_count, extracted_text
        except ValidationFailedError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to parse PDF content")
            raise ParsingError("Unable to parse the uploaded PDF.") from exc
