from __future__ import annotations

from pydantic import BaseModel


class ResumeUploadResponse(BaseModel):
    resume_id: str
    filename: str
    page_count: int
    text: str
    status: str
