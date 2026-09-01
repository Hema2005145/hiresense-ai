"""
Pydantic schemas for the RAG (Retrieval-Augmented Generation) endpoints.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    """Request payload for the RAG query endpoint.

    The user asks a question about a specific resume+JD pair, and
    optionally provides company document texts for context.
    """

    resume_id: UUID = Field(
        description="UUID of the resume to query against"
    )
    job_id: UUID = Field(
        description="UUID of the job description to query against"
    )
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="The user's question (e.g. 'What interview topics should I prepare for?')",
    )
    company_docs: list[str] | None = Field(
        default=None,
        description="Optional list of company document texts for additional context",
    )


class RAGQueryResponse(BaseModel):
    """Response returned by the RAG query endpoint."""

    answer: str = Field(description="The generated answer based on retrieved context")


class RAGInterviewQuestionsRequest(BaseModel):
    """Request payload for generating interview questions."""

    resume_id: UUID = Field(description="UUID of the resume")
    job_id: UUID = Field(description="UUID of the job description")
    company_docs: list[str] | None = Field(
        default=None,
        description="Optional list of company document texts",
    )


class RAGInterviewQuestionsResponse(BaseModel):
    """Response containing generated interview questions."""

    questions: str = Field(description="Numbered list of interview questions")


class RAGSummaryRequest(BaseModel):
    """Request payload for generating a candidate summary."""

    resume_id: UUID = Field(description="UUID of the resume")
    job_id: UUID = Field(description="UUID of the job description")
    company_docs: list[str] | None = Field(
        default=None,
        description="Optional list of company document texts",
    )


class RAGSummaryResponse(BaseModel):
    """Response containing the candidate summary and fit assessment."""

    summary: str = Field(description="Candidate summary with fit assessment and recommendation")