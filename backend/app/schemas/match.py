from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreContribution(BaseModel):
    label: str
    score: int = Field(ge=0, le=100)
    weight: float = Field(ge=0, le=1)
    contribution: float = Field(ge=0, le=100)


class MatchScoreResponse(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    skill_match: int = Field(ge=0, le=100)
    experience_match: int = Field(ge=0, le=100)
    education_match: int = Field(ge=0, le=100)
    keyword_match: int = Field(ge=0, le=100)
    overall_score_breakdown: list[ScoreContribution]
    matched_skills: list[str]
    missing_skills: list[str]
    matched_keywords: list[str]
    missing_keywords: list[str]
    strengths: list[str]
    weaknesses: list[str]
    recommendations: list[str]
