"""
REST endpoints for Retrieval-Augmented Generation (RAG).

Provides:
    POST /api/v1/rag/query          — Answer a question based on resume+JD context
    POST /api/v1/rag/interview-questions — Generate interview questions
    POST /api/v1/rag/summary        — Generate candidate summary

All endpoints follow the same pattern as the predictions router:
fetch resume/JD from DB, parse them, then run the RAG pipeline.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.ai.llm_provider import LLMProvider
from app.db.session import get_db
from app.dependencies import get_llm_provider_dependency, get_settings
from app.repositories.job_description_repository import JobDescriptionRepository
from app.repositories.resume_repository import ResumeRepository
from app.schemas.rag import (
    RAGInterviewQuestionsRequest,
    RAGInterviewQuestionsResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGSummaryRequest,
    RAGSummaryResponse,
)
from app.services.resume_parser import ResumeParser
from app.services.job_description_parser import JobDescriptionParser
from app.rag.rag_service import RAGService

router = APIRouter(tags=["rag"])
logger = logging.getLogger(__name__)


def _get_resume_and_jd_text(
    db: Session,
    resume_id: str,
    job_id: str,
) -> tuple[str, str]:
    """Fetch resume and job description from DB and return their text.

    Returns:
        Tuple of (resume_text, jd_text).

    Raises:
        NotFoundError: If either entity is not found.
    """
    from app.core.exceptions import NotFoundError
    from uuid import UUID

    resume_repo = ResumeRepository()
    jd_repo = JobDescriptionRepository()

    resume_uuid = UUID(resume_id)
    jd_uuid = UUID(job_id)

    resume = resume_repo.get_by_id(db, resume_uuid)
    if resume is None:
        raise NotFoundError("Resume not found.", details={"resume_id": resume_id})

    job_description = jd_repo.get_by_id(db, jd_uuid)
    if job_description is None:
        raise NotFoundError(
            "Job description not found.", details={"job_id": job_id}
        )

    # Parse to get clean structured text
    resume_parser = ResumeParser()
    resume_data = resume_parser.parse(resume.text)

    jd_parser = JobDescriptionParser()
    jd_data = jd_parser.parse(job_description.text)

    # Build full text representations
    resume_text = _build_resume_text(resume_data)
    jd_text = _build_jd_text(jd_data)

    return resume_text, jd_text


def _build_resume_text(resume_data: dict) -> str:
    """Build a plain-text representation from parsed resume data."""
    parts: list[str] = []

    if resume_data.get("name"):
        parts.append(f"Name: {resume_data['name']}")

    if resume_data.get("email"):
        parts.append(f"Email: {resume_data['email']}")

    # Fix: resume parser returns "phone_number" not "phone"
    if resume_data.get("phone_number"):
        parts.append(f"Phone: {resume_data['phone_number']}")

    if resume_data.get("skills"):
        parts.append(f"Skills: {', '.join(resume_data['skills'])}")

    if resume_data.get("education"):
        parts.append(f"Education: {resume_data['education']}")

    if resume_data.get("experience"):
        parts.append(f"Experience: {resume_data['experience']}")

    if resume_data.get("projects"):
        projects = resume_data["projects"]
        if isinstance(projects, str):
            parts.append(f"Projects: {projects}")
        elif isinstance(projects, list):
            parts.append(f"Projects: {', '.join(projects)}")

    if resume_data.get("certifications"):
        certs = resume_data["certifications"]
        if isinstance(certs, str):
            parts.append(f"Certifications: {certs}")
        elif isinstance(certs, list):
            parts.append(f"Certifications: {', '.join(certs)}")

    return "\n".join(parts)


def _build_jd_text(jd_data: dict) -> str:
    """Build a plain-text representation from parsed JD data."""
    parts: list[str] = []

    # Fix: JD parser returns "job_title" not "title"
    if jd_data.get("job_title"):
        parts.append(f"Title: {jd_data['job_title']}")

    if jd_data.get("company_name"):
        parts.append(f"Company: {jd_data['company_name']}")

    if jd_data.get("required_skills"):
        parts.append(f"Required Skills: {', '.join(jd_data['required_skills'])}")

    if jd_data.get("preferred_skills"):
        parts.append(f"Preferred Skills: {', '.join(jd_data['preferred_skills'])}")

    if jd_data.get("responsibilities"):
        responsibilities = jd_data["responsibilities"]
        if isinstance(responsibilities, list):
            parts.append(f"Responsibilities: {', '.join(responsibilities)}")
        else:
            parts.append(f"Responsibilities: {responsibilities}")

    # Fix: JD parser returns "required_experience" not "requirements"
    if jd_data.get("required_experience"):
        exp = jd_data["required_experience"]
        parts.append(f"Experience Required: {exp}")

    if jd_data.get("education_requirements"):
        edu = jd_data["education_requirements"]
        parts.append(f"Education Requirements: {edu}")

    if jd_data.get("keywords"):
        parts.append(f"Keywords: {', '.join(jd_data['keywords'])}")

    return "\n".join(parts)


@router.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(
    payload: RAGQueryRequest,
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_llm_provider_dependency),
) -> RAGQueryResponse:
    """Answer a question based on resume and job description context.

    The RAG pipeline:
    1. Fetches and parses the resume + JD.
    2. Chunks and indexes them via sentence-transformers + FAISS.
    3. Retrieves the top-k most relevant chunks for the question.
    4. Generates an answer using the LLM (Gemini/OpenAI/Claude).

    Temporary debug logs added to trace blocking points.
    """
    logger.info("[RAG DEBUG] request received: resume_id=%s job_id=%s", payload.resume_id, payload.job_id)

    resume_text, jd_text = _get_resume_and_jd_text(
        db, str(payload.resume_id), str(payload.job_id)
    )
    logger.info("[RAG DEBUG] resume/JD loaded")

    rag_service = RAGService(llm_provider=llm_provider)
    logger.info("[RAG DEBUG] RAGService instantiated")
    answer = rag_service.answer_question(
        resume_text=resume_text,
        jd_text=jd_text,
        question=payload.question,
        company_docs=payload.company_docs,
    )

    logger.info("[RAG DEBUG] response returned to route")
    return RAGQueryResponse(answer=answer)


@router.post("/rag/interview-questions", response_model=RAGInterviewQuestionsResponse)
def rag_interview_questions(
    payload: RAGInterviewQuestionsRequest,
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_llm_provider_dependency),
) -> RAGInterviewQuestionsResponse:
    """Generate likely interview questions for the candidate based on
    their resume and the job description."""
    resume_text, jd_text = _get_resume_and_jd_text(
        db, str(payload.resume_id), str(payload.job_id)
    )

    rag_service = RAGService(llm_provider=llm_provider)
    questions = rag_service.generate_interview_questions(
        resume_text=resume_text,
        jd_text=jd_text,
        company_docs=payload.company_docs,
    )

    return RAGInterviewQuestionsResponse(questions=questions)


@router.post("/rag/summary", response_model=RAGSummaryResponse)
def rag_summary(
    payload: RAGSummaryRequest,
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_llm_provider_dependency),
) -> RAGSummaryResponse:
    """Generate a candidate summary and fit assessment based on their
    resume and the job description."""
    resume_text, jd_text = _get_resume_and_jd_text(
        db, str(payload.resume_id), str(payload.job_id)
    )

    rag_service = RAGService(llm_provider=llm_provider)
    summary = rag_service.generate_summary(
        resume_text=resume_text,
        jd_text=jd_text,
        company_docs=payload.company_docs,
    )

    return RAGSummaryResponse(summary=summary)