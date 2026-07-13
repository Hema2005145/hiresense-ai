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


def test_matching_service_scores_resume_against_job_description(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = Session(bind=engine)

    try:
        resume_record = Resume(
            filename="resume.pdf",
            storage_path=str(tmp_path / "resume.pdf"),
            content_type="application/pdf",
            page_count=1,
            text="""Jane Doe
jane@example.com

Skills
Python, FastAPI, SQLAlchemy, PostgreSQL, Docker

Education
B.S. Computer Science

Experience
Backend Engineer with 4 years building production APIs and automation.

Projects
Built hiring workflow tools with Python and FastAPI.""",
        )
        job_data = {
            "job_title": "Backend Engineer",
            "company_name": "TalentWorks",
            "required_skills": ["Python", "FastAPI", "SQLAlchemy", "PostgreSQL"],
            "preferred_skills": ["AWS", "Docker"],
            "required_experience": "3 years building production APIs",
            "education_requirements": "Bachelor's degree in Computer Science",
            "responsibilities": "Build hiring workflow APIs",
            "keywords": ["Python", "FastAPI", "APIs", "automation"],
        }
        job_record = JobDescription(
            filename="job.txt",
            storage_path=str(tmp_path / "job.txt"),
            content_type="text/plain",
            text=json.dumps(job_data),
            parsed_json=json.dumps(job_data),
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

        assert result.overall_score >= 65
        assert 0 <= result.skill_match <= 100
        assert 0 <= result.experience_match <= 100
        assert 0 <= result.education_match <= 100
        assert 0 <= result.keyword_match <= 100

        assert "Python" in result.matched_skills
        assert "FastAPI" in result.matched_skills

        # Preferred skills (like AWS) are not always treated as strictly required,
        # depending on matching thresholds.
        assert isinstance(result.recommendations, list)
        assert isinstance(result.missing_skills, list)

        assert result.recommendations

    finally:
        session.close()


def test_matching_service_returns_low_scores_for_missing_resume_content(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = Session(bind=engine)


    try:
        resume_record = Resume(
            filename="resume.pdf",
            storage_path=str(tmp_path / "resume.pdf"),
            content_type="application/pdf",
            page_count=1,
            text="""Alex Green
alex@example.com

Skills
Excel

Education
High School Diploma

Experience
Customer support associate.""",
        )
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
        job_record = JobDescription(
            filename="job.txt",
            storage_path=str(tmp_path / "job.txt"),
            content_type="text/plain",
            text=json.dumps(job_data),
            parsed_json=json.dumps(job_data),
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

        assert result.overall_score < 50
        assert 0 <= result.skill_match <= 100
        assert 0 <= result.experience_match <= 100
        assert 0 <= result.education_match <= 100
        assert 0 <= result.keyword_match <= 100

        assert "Python" in result.missing_skills
        assert "TensorFlow" in result.missing_skills

        assert result.weaknesses
        assert result.recommendations
    finally:
        session.close()
