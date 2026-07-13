from __future__ import annotations

import json
import math
import re
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import job_description, resume  # noqa: F401
from app.models.base import Base
from app.models.job_description import JobDescription
from app.models.resume import Resume
from app.services.matching_service import MatchingService


def _match_resume_against_job(
    tmp_path: Path,
    resume_text: str,
    job_data: dict,
    job_text: str | None = None,
    parsed_json: dict | None = None,
):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = Session(bind=engine)

    resume_record = Resume(
        filename="resume.pdf",
        storage_path=str(tmp_path / "resume.pdf"),
        content_type="application/pdf",
        page_count=1,
        text=resume_text,
    )
    job_record = JobDescription(
        filename="job.txt",
        storage_path=str(tmp_path / "job.txt"),
        content_type="text/plain",
        text=job_text or json.dumps(job_data),
        parsed_json=json.dumps(parsed_json or job_data),
    )
    session.add_all([resume_record, job_record])
    session.commit()

    service = MatchingService(
        settings=Settings(debug=False),
        embedding_model=FakeEmbeddingModel(),
    )
    result = service.match_resume_to_job(
        session,
        resume_id=resume_record.id,
        job_id=job_record.id,
    )
    session.close()
    return result


class FakeEmbeddingModel:
    def encode(self, texts: list[str]) -> list[list[float]]:
        vocabulary = sorted(
            {
                token
                for text in texts
                for token in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", text.lower())
            }
        )
        if not vocabulary:
            return [[0.0] for _ in texts]

        index = {token: position for position, token in enumerate(vocabulary)}
        vectors = []
        for text in texts:
            vector = [0.0] * len(vocabulary)
            for token in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", text.lower()):
                vector[index[token]] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def test_matching_service_returns_perfect_match(tmp_path: Path) -> None:
    resume_text = """Jane Doe
jane@example.com

Skills
Python, FastAPI, SQLAlchemy, PostgreSQL, Docker, AWS

Education
Bachelor's degree in Computer Science

Experience
Backend Engineer with 5 years building production APIs and automation.

Projects
Built hiring workflow tools with Python and FastAPI for API automation."""
    job_data = {
        "job_title": "Backend Engineer",
        "company_name": "TalentWorks",
        "required_skills": ["Python", "FastAPI", "SQLAlchemy", "PostgreSQL"],
        "preferred_skills": ["AWS", "Docker"],
        "required_experience": "5 years building production APIs",
        "education_requirements": "Bachelor's degree in Computer Science",
        "responsibilities": "Build hiring workflow APIs",
        "keywords": ["Python", "FastAPI", "APIs", "automation", "the"],
    }

    result = _match_resume_against_job(tmp_path, resume_text, job_data)

    assert result.overall_score >= 90
    assert result.skill_match == 100
    assert result.keyword_match == 100
    assert set(result.matched_skills) == {
        "Python",
        "FastAPI",
        "SQLAlchemy",
        "PostgreSQL",
        "AWS",
        "Docker",
    }
    assert result.missing_skills == []
    assert set(result.matched_keywords) == {
        "Python",
        "FastAPI",
        "APIs",
        "automation",
        "SQLAlchemy",
        "PostgreSQL",
        "AWS",
        "Docker",
    }
    assert result.missing_keywords == []
    assert len(result.overall_score_breakdown) == 4
    assert round(sum(item.contribution for item in result.overall_score_breakdown)) == result.overall_score


def test_matching_service_returns_partial_match(tmp_path: Path) -> None:
    resume_text = """Jane Doe
jane@example.com

Skills
Python, FastAPI, PostgreSQL

Education
B.S. Computer Science

Experience
Backend Engineer with 2 years building APIs.

Projects
Built hiring workflow tools with Python and FastAPI."""
    job_data = {
        "job_title": "Backend Engineer",
        "company_name": "TalentWorks",
        "required_skills": ["Python", "FastAPI", "SQLAlchemy", "PostgreSQL"],
        "preferred_skills": ["AWS", "Docker"],
        "required_experience": "4 years building production APIs",
        "education_requirements": "Bachelor's degree in Computer Science",
        "responsibilities": "Build hiring workflow APIs",
        "keywords": ["Python", "FastAPI", "APIs", "automation"],
    }

    result = _match_resume_against_job(tmp_path, resume_text, job_data)

    assert 50 <= result.overall_score < 90
    assert "Python" in result.matched_skills
    assert "FastAPI" in result.matched_skills
    assert "SQLAlchemy" in result.missing_skills
    assert "AWS" in result.missing_skills
    assert "Python" in result.matched_keywords
    assert "automation" in result.missing_keywords
    assert result.overall_score_breakdown[0].label == "Skill Match"
    assert result.overall_score_breakdown[0].weight == 0.40


def test_matching_service_recovers_matched_skills_from_job_text_when_stored_skills_are_empty(
    tmp_path: Path,
) -> None:
    resume_text = """Jane Doe
jane@example.com

Skills: Python, FastAPI, PostgreSQL
Education: B.S. Computer Science
Experience: Backend Engineer with 3 years building APIs."""
    job_text = """Backend Engineer
TalentWorks

Required Skills: Python, FastAPI, PostgreSQL
Experience Required: 3 years building APIs
Education Requirements: Bachelor's degree"""
    stale_job_data = {
        "job_title": "Backend Engineer",
        "company_name": "TalentWorks",
        "required_skills": [],
        "preferred_skills": [],
        "required_experience": "3 years building APIs",
        "education_requirements": "Bachelor's degree",
        "responsibilities": "",
        "keywords": ["Python", "FastAPI", "PostgreSQL"],
    }

    result = _match_resume_against_job(
        tmp_path,
        resume_text,
        stale_job_data,
        job_text=job_text,
        parsed_json=stale_job_data,
    )

    assert result.skill_match == 100
    assert result.missing_skills == []
    assert result.matched_skills == ["Python", "FastAPI", "PostgreSQL"]


def test_matching_service_returns_poor_match(tmp_path: Path) -> None:
    resume_text = """Alex Green
alex@example.com

Skills
Excel

Education
High School Diploma

Experience
Customer support associate."""
    job_data = {
        "job_title": "ML Engineer",
        "company_name": "Insight Grid",
        "required_skills": ["Python", "TensorFlow", "NLP"],
        "preferred_skills": ["Docker"],
        "required_experience": "5 years building machine learning systems",
        "education_requirements": "Master's degree in Computer Science",
        "responsibilities": "Train ranking models",
        "keywords": ["machine learning", "NLP", "models"],
    }

    result = _match_resume_against_job(tmp_path, resume_text, job_data)

    assert result.overall_score < 50
    assert 0 <= result.skill_match <= 100
    assert 0 <= result.experience_match <= 100
    assert 0 <= result.education_match <= 100
    assert 0 <= result.keyword_match <= 100

    assert result.matched_skills == []
    assert "Python" in result.missing_skills
    assert "TensorFlow" in result.missing_skills
    assert "Docker" in result.missing_skills
    assert result.matched_keywords == []
    assert "machine learning" in result.missing_keywords
    assert "NLP" in result.missing_keywords

    assert result.weaknesses
    assert result.recommendations
