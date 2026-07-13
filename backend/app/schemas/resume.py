from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ResumeUploadResponse(BaseModel):
    resume_id: str
    filename: str
    page_count: int
    text: str
    status: str
    parsed_data: dict[str, Any]
