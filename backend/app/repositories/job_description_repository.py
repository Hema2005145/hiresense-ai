from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.models.job_description import JobDescription


class JobDescriptionRepository:
    def get_by_id(self, db: Session, job_id: UUID) -> JobDescription | None:
        return db.get(JobDescription, job_id)

    def create(
        self,
        db: Session,
        *,
        filename: str,
        storage_path: str,
        content_type: str,
        text: str,
        parsed_json: str,
    ) -> JobDescription:
        jd = JobDescription(
            filename=filename,
            storage_path=storage_path,
            content_type=content_type,
            text=text,
            parsed_json=parsed_json,
            status="parsed",
        )
        db.add(jd)
        db.flush()
        return jd
