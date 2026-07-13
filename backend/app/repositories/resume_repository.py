from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.models.resume import Resume


class ResumeRepository:
    def get_by_id(self, db: Session, resume_id: UUID) -> Resume | None:
        return db.get(Resume, resume_id)

    def create(
        self,
        db: Session,
        *,
        filename: str,
        storage_path: str,
        content_type: str,
        page_count: int,
        text: str,
    ) -> Resume:
        resume = Resume(
            filename=filename,
            storage_path=storage_path,
            content_type=content_type,
            page_count=page_count,
            text=text,
            status="success",
        )
        db.add(resume)
        db.flush()
        return resume
