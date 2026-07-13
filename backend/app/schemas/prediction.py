"""
Pydantic schemas for the ML candidate shortlisting prediction endpoint.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request payload for the shortlisting prediction endpoint."""

    resume_id: UUID
    job_id: UUID


class PredictionResponse(BaseModel):
    """Response returned by the shortlisting prediction endpoint."""

    prediction: str = Field(
        description='Either "Likely Shortlisted" or "Not Likely Shortlisted"'
    )
    probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Probability score between 0.0 and 1.0",
    )