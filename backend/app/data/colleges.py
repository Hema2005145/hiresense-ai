from __future__ import annotations

import json
from uuid import UUID, uuid5, NAMESPACE_DNS
from typing import Any
from sqlalchemy.orm import Session

from app.models.job_description import JobDescription

# Predefined College JDs with required skills
COLLEGE_JDS: list[dict[str, Any]] = [
    {
        "college_id": "college-a",
        "name": "College A",
        "job_title": "Software Development Engineer (Campus Recruitment)",
        "company_name": "TechCorp Campus Drive",
        "required_skills": ["C++", "DSA", "OOPS"],
        "preferred_skills": ["Git", "Debugging", "Problem Solving"],
        "required_experience": "Fresh Graduate / 0-1 years",
        "education_requirements": "B.Tech / B.E. in Computer Science or related branch",
        "responsibilities": (
            "Design and develop high-performance software components in C++.\n"
            "Implement efficient data structures and algorithms (DSA).\n"
            "Apply object-oriented programming (OOPS) principles to maintainable code."
        ),
        "keywords": ["C++", "DSA", "OOPS", "Algorithms", "Data Structures", "OOP"],
    },
    {
        "college_id": "college-b",
        "name": "College B",
        "job_title": "Backend Software Engineer (Campus Recruitment)",
        "company_name": "CloudScale Solutions",
        "required_skills": ["Python", "SQL", "FastAPI"],
        "preferred_skills": ["Docker", "PostgreSQL", "REST APIs"],
        "required_experience": "Fresh Graduate / 0-1 years",
        "education_requirements": "B.Tech / B.E. / MCA in Computer Science or IT",
        "responsibilities": (
            "Develop robust backend microservices using Python and FastAPI.\n"
            "Design relational schemas and write optimized SQL queries.\n"
            "Build secure RESTful APIs with OpenAPI documentation."
        ),
        "keywords": ["Python", "SQL", "FastAPI", "REST", "Database", "Backend"],
    },
    {
        "college_id": "college-c",
        "name": "College C",
        "job_title": "Systems & Network Engineer (Campus Recruitment)",
        "company_name": "NetCore Infrastructure",
        "required_skills": ["Computer Networks", "TCP/IP", "Linux"],
        "preferred_skills": ["Bash", "Wireshark", "Network Security"],
        "required_experience": "Fresh Graduate / 0-1 years",
        "education_requirements": "B.Tech / B.E. in Computer Science, IT, or ECE",
        "responsibilities": (
            "Configure and maintain Linux server environments.\n"
            "Analyze network protocols using TCP/IP principles.\n"
            "Troubleshoot routing, subnetting, and system networking issues."
        ),
        "keywords": ["Computer Networks", "TCP/IP", "Linux", "Networking", "Protocols", "Bash"],
    },
    {
        "college_id": "college-d",
        "name": "College D",
        "job_title": "AI / ML Engineer (Campus Recruitment)",
        "company_name": "DataMind Analytics",
        "required_skills": ["Python", "Machine Learning", "Statistics"],
        "preferred_skills": ["Pandas", "Scikit-Learn", "NumPy"],
        "required_experience": "Fresh Graduate / 0-1 years",
        "education_requirements": "B.Tech / B.E. / M.Sc in Data Science, CS, or Mathematics",
        "responsibilities": (
            "Build and evaluate machine learning models for predictive analytics.\n"
            "Perform exploratory data analysis and hypothesis testing using Statistics.\n"
            "Write clean, modular Python code for data pipelines."
        ),
        "keywords": ["Python", "Machine Learning", "Statistics", "Data Science", "Scikit-Learn", "ML"],
    },
]


def ensure_college_jds_in_db(db: Session) -> list[dict[str, Any]]:
    """Ensures each college JD exists in the database with a deterministic UUID."""
    results = []
    for item in COLLEGE_JDS:
        # Deterministic UUID based on college_id
        fixed_uuid = uuid5(NAMESPACE_DNS, f"hiresense.college.{item['college_id']}")
        jd = db.get(JobDescription, fixed_uuid)

        parsed_data = {
            "job_title": item["job_title"],
            "company_name": item["company_name"],
            "required_skills": item["required_skills"],
            "preferred_skills": item["preferred_skills"],
            "required_experience": item["required_experience"],
            "education_requirements": item["education_requirements"],
            "responsibilities": item["responsibilities"],
            "keywords": item["keywords"],
        }
        text_content = (
            f"Job Title: {item['job_title']}\n"
            f"Company: {item['company_name']}\n\n"
            f"Required Skills: {', '.join(item['required_skills'])}\n"
            f"Preferred Skills: {', '.join(item['preferred_skills'])}\n"
            f"Experience: {item['required_experience']}\n"
            f"Education: {item['education_requirements']}\n\n"
            f"Responsibilities:\n{item['responsibilities']}\n"
        )

        if jd is None:
            jd = JobDescription(
                id=fixed_uuid,
                filename=f"{item['college_id']}_jd.txt",
                storage_path=f"data/uploads/{item['college_id']}_jd.txt",
                content_type="text/plain",
                text=text_content,
                parsed_json=json.dumps(parsed_data),
                status="parsed",
            )
            db.add(jd)
            db.commit()
            db.refresh(jd)

        results.append({
            "job_id": str(jd.id),
            "college_id": item["college_id"],
            "name": item["name"],
            "job_title": item["job_title"],
            "company_name": item["company_name"],
            "required_skills": item["required_skills"],
            "parsed_data": parsed_data,
            "text": jd.text,
        })
    return results

