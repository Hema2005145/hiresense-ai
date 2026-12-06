from __future__ import annotations

import json
from uuid import uuid4
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.data.colleges import ensure_college_jds_in_db, COLLEGE_JDS
from app.data.question_bank import QUESTION_BANK, QUESTION_BY_ID
from app.models.base import Base
from app.models.job_description import JobDescription
from app.schemas.assessment import AssessmentAnswerSubmission
from app.services.assessment_service import AssessmentService


@pytest.fixture
def in_memory_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


def test_question_bank_completeness():
    """Ensure question bank contains questions for all 11 required skills."""
    required_skills = {
        "c++", "dsa", "oops", "python", "sql", "fastapi",
        "computer networks", "tcp/ip", "linux", "machine learning", "statistics"
    }
    bank_skills = {q["skill"].lower() for q in QUESTION_BANK}
    missing = required_skills - bank_skills
    assert not missing, f"Question bank missing required skills: {missing}"

    for q in QUESTION_BANK:
        assert q["id"]
        assert q["question"]
        assert len(q["options"]) >= 3
        assert q["correct_answer"] in q["options"]
        assert q["difficulty"] in {"easy", "medium", "hard"}


def test_ensure_colleges_seeded(in_memory_db):
    """Ensure the 4 college JDs are seeded into DB with required skills."""
    colleges = ensure_college_jds_in_db(in_memory_db)
    assert len(colleges) == 4
    college_names = [c["name"] for c in colleges]
    assert "College A" in college_names
    assert "College B" in college_names
    assert "College C" in college_names
    assert "College D" in college_names

    # Check skills for College A
    college_a = next(c for c in colleges if c["name"] == "College A")
    assert college_a["required_skills"] == ["C++", "DSA", "OOPS"]


def test_get_questions_for_college_a(in_memory_db):
    """AssessmentService selects questions matching College A's skills (C++, DSA, OOPS)."""
    colleges = ensure_college_jds_in_db(in_memory_db)
    college_a = next(c for c in colleges if c["name"] == "College A")

    service = AssessmentService()
    res = service.get_questions_for_assessment(in_memory_db, job_id=college_a["job_id"], max_per_skill=2)

    assert res.total_questions > 0
    question_skills = {q.skill.upper() for q in res.questions}
    assert "C++" in question_skills or "CPP" in question_skills
    assert "DSA" in question_skills
    assert "OOPS" in question_skills


def test_evaluate_assessment_scoring():
    """AssessmentService evaluates answers and calculates correct percentage scores."""
    service = AssessmentService()

    # Pick 2 C++ questions and 1 DSA question
    q_cpp1 = QUESTION_BY_ID["cpp_1"]
    q_cpp2 = QUESTION_BY_ID["cpp_2"]
    q_dsa1 = QUESTION_BY_ID["dsa_1"]

    # Submit 2 correct, 1 incorrect
    answers = {
        q_cpp1["id"]: q_cpp1["correct_answer"],
        q_cpp2["id"]: q_cpp2["correct_answer"],
        q_dsa1["id"]: "Wrong Answer",
    }

    result = service.evaluate(answers)

    assert result.total_questions == 3
    assert result.correct_answers == 2
    assert result.overall_score == 66.7
    assert result.skill_scores["C++"].correct == 2
    assert result.skill_scores["C++"].total == 2
    assert result.skill_scores["C++"].percentage == 100.0
    assert result.skill_scores["DSA"].correct == 0
    assert result.skill_scores["DSA"].total == 1
    assert result.skill_scores["DSA"].percentage == 0.0

