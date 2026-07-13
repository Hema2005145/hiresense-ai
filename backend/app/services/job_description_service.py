from __future__ import annotations

import json
import logging
from pathlib import Path
from uuid import uuid4

import fitz
from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings, Settings
from app.core.exceptions import FileTooLargeError, ParsingError, UnsupportedFileTypeError, ValidationFailedError
from app.repositories.job_description_repository import JobDescriptionRepository
from app.schemas.job_description import JobDescriptionUploadResponse
from app.services.job_description_parser import JobDescriptionParser

logger = logging.getLogger(__name__)


class JobDescriptionService:
    ALLOWED_EXTENSIONS = {".pdf", ".txt"}

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.repository = JobDescriptionRepository()
        self.parser = JobDescriptionParser()

    def upload_job_description(self, file: UploadFile, db: Session) -> JobDescriptionUploadResponse:
        if not file.filename:
            raise ValidationFailedError("A filename is required.")

        ext = Path(file.filename).suffix.lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            logger.warning("Rejected unsupported JD upload: %s", file.filename)
            raise UnsupportedFileTypeError("Only PDF and TXT files are supported for job descriptions.")

        contents = file.file.read()
        if not contents:
            logger.warning("Rejected empty JD upload: %s", file.filename)
            raise ValidationFailedError("Uploaded file is empty.")

        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        if len(contents) > max_bytes:
            logger.warning(
                "Rejected oversized JD upload: %s (%d bytes)",
                file.filename,
                len(contents),
            )
            raise FileTooLargeError(f"File exceeds the {self.settings.max_upload_size_mb} MB limit.")

        upload_dir = self._resolve_upload_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)

        stored_name = f"{uuid4()}{ext}"
        storage_path = upload_dir / stored_name
        storage_path.write_bytes(contents)

        # extract text
        text = self._extract_text(contents, ext)

        # parse
        parsed = self.parser.parse(text)

        jd = self.repository.create(
            db,
            filename=stored_name,
            storage_path=str(storage_path),
            content_type="text/plain" if ext == ".txt" else "application/pdf",
            text=text,
            parsed_json=json.dumps(parsed),
        )
        db.commit()

        logger.info("Stored job description %s at %s", jd.id, storage_path)

        return JobDescriptionUploadResponse(
            job_id=str(jd.id),
            filename=stored_name,
            text=text,
            parsed_data=parsed,
            status="success",
        )

    def _resolve_upload_dir(self) -> Path:
        upload_dir = Path(self.settings.upload_dir)
        if upload_dir.is_absolute():
            return upload_dir
        return Path(__file__).resolve().parents[2] / upload_dir

    def _extract_text(self, contents: bytes, ext: str) -> str:
        try:
            if ext == ".pdf":
                with fitz.open(stream=contents, filetype="pdf") as document:
                    chunks = [page.get_text("text") or "" for page in document]
                    return "\n\n".join(chunks).strip()
            else:
                # assume text
                return contents.decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to extract job description text")
            raise ParsingError("Unable to parse the uploaded job description.") from exc
