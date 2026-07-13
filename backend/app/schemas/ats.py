from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class ATSAnalysisRequest(BaseModel):
    resume_id: UUID
    job_id: UUID


class ATSScoreBreakdown(BaseModel):
    skills: int = Field(ge=0, le=100)
    experience: int = Field(ge=0, le=100)
    education: int = Field(ge=0, le=100)
    keywords: int = Field(ge=0, le=100)
    projects: int = Field(ge=0, le=100)
    certifications: int = Field(ge=0, le=100)
    completeness: int = Field(ge=0, le=100)


class ATSAnalysisResponse(BaseModel):
    ats_score: int = Field(ge=0, le=100)
    grade: str
    confidence: int = Field(ge=0, le=100)
    hiring_recommendation: str
    score_breakdown: ATSScoreBreakdown
    missing_skills: list[str]
    missing_keywords: list[str]
    strengths: list[str]
    weaknesses: list[str]
    recommendations: list[str]
