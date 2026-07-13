from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class JobDescriptionUploadResponse(BaseModel):
    job_id: str
    filename: str
    text: str
    parsed_data: dict[str, Any]
    status: str
