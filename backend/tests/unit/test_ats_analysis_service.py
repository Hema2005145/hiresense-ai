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
from app.services.ats_analysis_service import ATSAnalysisService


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


def _analyze_resume(
    tmp_path: Path,
    resume_text: str,
    job_data: dict,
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
        text=json.dumps(job_data),
        parsed_json=json.dumps(job_data),
    )
    session.add_all([resume_record, job_record])
    session.commit()

    service = ATSAnalysisService(
        settings=Settings(debug=False),
        embedding_model=FakeEmbeddingModel(),
    )
    result = service.analyze(
        session,
        resume_id=resume_record.id,
        job_id=job_record.id,
    )
    session.close()
    return result


def test_ats_analysis_returns_strong_result_for_complete_resume(tmp_path: Path) -> None:
    resume_text = """Jane Doe
jane@example.com
+1 555 123 4567

Skills
Python, FastAPI, SQLAlchemy, PostgreSQL, Docker, AWS

Education
Bachelor's degree in Computer Science

Experience
Backend Engineer with 5 years building production APIs and automation.

Projects
Built hiring workflow APIs with Python, FastAPI, PostgreSQL, and Docker, improving screening speed by 35%.

Certifications
AWS Certified Developer"""
    job_data = {
        "job_title": "Backend Engineer",
        "company_name": "TalentWorks",
        "required_skills": ["Python", "FastAPI", "SQLAlchemy", "PostgreSQL"],
        "preferred_skills": ["AWS", "Docker"],
        "required_experience": "5 years building production APIs",
        "education_requirements": "Bachelor's degree in Computer Science",
        "responsibilities": "Build hiring workflow APIs",
        "keywords": ["Python", "FastAPI", "APIs", "automation"],
    }

    result = _analyze_resume(tmp_path, resume_text, job_data)

    assert result.ats_score >= 85
    assert result.grade in {"A", "A+"}
    assert result.hiring_recommendation in {"Recommended", "Strongly Recommended"}
    assert result.score_breakdown.skills == 100
    assert result.score_breakdown.projects >= 90
    assert result.score_breakdown.completeness == 100
    assert result.missing_skills == []
    assert result.confidence >= 85
    assert result.strengths


def test_ats_analysis_returns_consider_for_partial_resume(tmp_path: Path) -> None:
    resume_text = """Jane Doe
jane@example.com

Skills
Python, FastAPI, PostgreSQL

Education
B.S. Computer Science

Experience
Backend Engineer with 2 years building APIs.

Projects
Built a hiring workflow API."""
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

    result = _analyze_resume(tmp_path, resume_text, job_data)

    assert 55 <= result.ats_score < 85
    assert result.grade in {"C", "B", "A"}
    assert result.hiring_recommendation in {"Consider", "Recommended"}
    assert "SQLAlchemy" in result.missing_skills
    assert result.score_breakdown.completeness < 100
    assert result.weaknesses
    assert result.recommendations


def test_ats_analysis_returns_not_recommended_for_poor_resume(tmp_path: Path) -> None:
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

    result = _analyze_resume(tmp_path, resume_text, job_data)

    assert result.ats_score < 60
    assert result.grade == "D"
    assert result.hiring_recommendation == "Not Recommended"
    assert result.score_breakdown.skills < 50
    assert "Python" in result.missing_skills
    assert result.missing_keywords
    assert result.weaknesses
    assert result.recommendations
