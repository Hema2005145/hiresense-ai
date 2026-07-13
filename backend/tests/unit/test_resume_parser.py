from __future__ import annotations

from app.services.resume_parser import ResumeParser


def test_resume_parser_extracts_core_fields() -> None:
    parser = ResumeParser()
    text = """Jane Doe
jane@example.com
+1 555 123 4567

Skills
Python, FastAPI, SQLAlchemy

Education
B.S. Computer Science, 2022

Experience
Software Engineer at Acme Corp

Projects
Built a resume parser

Certifications
AWS Certified Developer"""

    result = parser.parse(text)

    assert result["name"] == "Jane Doe"
    assert result["email"] == "jane@example.com"
    assert result["phone_number"] == "+1 555 123 4567"
    assert "Python" in result["skills"]
    assert result["education"] == "B.S. Computer Science, 2022"
    assert result["experience"] == "Software Engineer at Acme Corp"
    assert result["projects"] == "Built a resume parser"
    assert result["certifications"] == "AWS Certified Developer"


def test_resume_parser_detects_section_aliases_and_certifications() -> None:
    parser = ResumeParser()
    text = """Alex Johnson
alex.johnson@example.com
(555) 222-3333

Technical Skills:
Python | FastAPI | SQLAlchemy | Docker

Academic Background
M.S. Data Science, 2024

Professional Experience
Backend Engineer, Built APIs for hiring workflows

Academic Projects
Resume ranking dashboard using NLP

Certifications and Licenses
Google Data Analytics Certificate"""

    result = parser.parse(text)

    assert result["name"] == "Alex Johnson"
    assert result["email"] == "alex.johnson@example.com"
    assert result["phone_number"] == "(555) 222-3333"
    assert result["skills"] == ["Python", "FastAPI", "SQLAlchemy", "Docker"]
    assert result["education"] == "M.S. Data Science, 2024"
    assert result["experience"] == "Backend Engineer, Built APIs for hiring workflows"
    assert result["projects"] == "Resume ranking dashboard using NLP"
    assert result["certifications"] == "Google Data Analytics Certificate"


def test_resume_parser_finds_known_skills_without_skills_section() -> None:
    parser = ResumeParser()
    text = """Priya Sharma
priya@example.com
+91 98765 43210

Experience
Developed machine learning services with Python, PostgreSQL, React, and AWS.

Projects
Built NLP search for resumes."""

    result = parser.parse(text)

    assert result["name"] == "Priya Sharma"
    assert result["email"] == "priya@example.com"
    assert result["phone_number"] == "+91 98765 43210"
    assert "Machine Learning" in result["skills"]
    assert "Python" in result["skills"]
    assert "PostgreSQL" in result["skills"]
    assert "React" in result["skills"]
    assert "AWS" in result["skills"]
    assert "NLP" in result["skills"]


def test_resume_parser_detects_inline_skill_heading() -> None:
    parser = ResumeParser()
    text = """Jane Doe
jane@example.com

Skills: Python, FastAPI, SQLAlchemy
Education: B.S. Computer Science
Experience: Backend Engineer building APIs"""

    result = parser.parse(text)

    assert result["skills"] == ["Python", "FastAPI", "SQLAlchemy"]
    assert result["education"] == "B.S. Computer Science"
    assert result["experience"] == "Backend Engineer building APIs"
