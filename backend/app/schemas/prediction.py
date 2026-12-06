"""
Pydantic schemas for the ML candidate shortlisting prediction endpoint.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request payload for the shortlisting prediction endpoint."""

    resume_id: UUID
    job_id: UUID
    assessment_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Candidate's skill assessment score (0-100), if completed",
    )
    assessment_skill_scores: dict[str, float] | None = Field(
        default=None,
        description="Optional map of skill name to candidate assessment percentage.",
    )
    model_name: Literal["random_forest", "xgboost", "lightgbm", "catboost", "svm"] | None = Field(
        default=None,
        description="Optional comparison model; omitted requests retain the legacy Random Forest.",
    )
    include_explanation: bool = Field(
        default=True,
        description="Include candidate-level SHAP contributions for the selected model.",
    )


class CandidateFeatureContribution(BaseModel):
    feature_name: str
    feature_label: str
    feature_value: float
    shap_value: float
    direction: Literal[
        "supports_shortlisting", "reduces_shortlisting", "neutral"
    ]


class CandidateExplanation(BaseModel):
    method: Literal["TreeSHAP", "KernelSHAP"]
    output_scale: str
    base_value: float
    final_output: float = Field(ge=0.0, le=1.0)
    reconstructed_output: float = Field(ge=-0.00001, le=1.00001)
    reconstruction_error: float = Field(ge=0.0)
    summary: str
    feature_contributions: list[CandidateFeatureContribution]
    waterfall_plot: str = Field(description="Candidate-specific waterfall plot as a PNG data URI.")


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
    assessment_score: float | None = Field(
        default=None,
        description="Assessment score incorporated into this prediction, if provided",
    )
    assessment_skill_scores: dict[str, float] | None = Field(
        default=None,
        description="Skill-wise assessment scores incorporated into this prediction.",
    )
    model_name: str = Field(default="random_forest", description="Model used for prediction.")
    model_metrics: dict | None = Field(
        default=None, description="Held-out evaluation metrics for the selected model."
    )
    explanation: CandidateExplanation | None = Field(
        default=None, description="Candidate-level SHAP contributions and waterfall plot."
    )
    candidate_id: str | None = Field(
        default=None, description="Resume ID associated with this prediction."
    )
    candidate_name: str | None = Field(
        default=None, description="Candidate name parsed from the resume."
    )
