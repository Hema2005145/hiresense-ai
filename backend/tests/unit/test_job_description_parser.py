from __future__ import annotations

from app.services.job_description_parser import JobDescriptionParser


def test_job_description_parser_extracts_core_fields() -> None:
    parser = JobDescriptionParser()
    text = """Job Title: Senior Backend Engineer
Company: TalentWorks Labs

Required Skills
Python, FastAPI, SQLAlchemy, PostgreSQL

Preferred Skills
Docker, AWS, LangChain

Experience Required
3+ years building production APIs

Education Requirements
Bachelor's degree in Computer Science or equivalent experience

Responsibilities
Build resume screening APIs
Collaborate with product and data teams
Improve hiring workflow automation"""

    result = parser.parse(text)

    assert result["job_title"] == "Senior Backend Engineer"
    assert result["company_name"] == "TalentWorks Labs"
    assert result["required_skills"] == [
        "Python",
        "FastAPI",
        "SQLAlchemy",
        "PostgreSQL",
    ]
    assert "Docker" in result["preferred_skills"]
    assert "AWS" in result["preferred_skills"]
    assert "LangChain" in result["preferred_skills"]
    assert result["required_experience"] == "3+ years building production APIs"
    assert "Computer Science" in result["education_requirements"]
    assert "Build resume screening APIs" in result["responsibilities"]
    assert "Python" in result["keywords"]
    assert "FastAPI" in result["keywords"]


def test_job_description_parser_detects_alias_headings() -> None:
    parser = JobDescriptionParser()
    text = """Machine Learning Engineer
Insight Grid

Must-have Skills:
Python | Machine Learning | TensorFlow | SQL

Nice to Have
React; Docker

Minimum Experience
2 years with NLP systems

Qualifications
M.S. preferred, B.S. accepted

Key Responsibilities
Train ranking models
Evaluate candidate matching quality"""

    result = parser.parse(text)

    assert result["job_title"] == "Machine Learning Engineer"
    assert result["company_name"] == "Insight Grid"
    assert "Machine Learning" in result["required_skills"]
    assert "TensorFlow" in result["required_skills"]
    assert "React" in result["preferred_skills"]
    assert "Docker" in result["preferred_skills"]
    assert result["required_experience"] == "2 years with NLP systems"
    assert result["education_requirements"] == "M.S. preferred, B.S. accepted"
    assert "Train ranking models" in result["responsibilities"]
    assert "NLP" in result["keywords"]


def test_job_description_parser_detects_inline_skill_headings() -> None:
    parser = JobDescriptionParser()
    text = """Backend Engineer
TalentWorks

Required Skills: Python, FastAPI, PostgreSQL
Preferred Skills: Docker, AWS
Experience Required: 3 years building APIs
Education Requirements: Bachelor's degree"""

    result = parser.parse(text)

    assert result["required_skills"] == ["Python", "FastAPI", "PostgreSQL"]
    assert result["preferred_skills"] == ["Docker", "AWS"]
    assert result["required_experience"] == "3 years building APIs"
    assert result["education_requirements"] == "Bachelor's degree"
