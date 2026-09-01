"""
Diagnostic test for scoring bugs in HireSense AI.

Tests:
1. Empty JD skills -> should NOT return 100% match
2. Empty JD experience -> should NOT return 100% match  
3. Empty JD education -> should NOT return 100% match
4. Empty JD keywords -> should NOT return 100% match
5. JD keyword extraction quality (no section headings)
6. Overall score with missing components
"""

import sys, json, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("scoring_test")

# ── Test Data ────────────────────────────────────────────────────────

RESUME_FULL_MATCH = """John Smith
john@email.com
+1-555-123-4567

Skills
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git, CI/CD

Experience
Senior Backend Developer at TechCorp (2020-2025)
- Designed microservices using FastAPI and PostgreSQL
- Deployed on AWS with Docker and Kubernetes
- 5+ years backend development experience

Education
Master of Science in Computer Science
Stanford University, 2018-2020

Projects
E-Commerce Platform: Built scalable backend

Certifications
AWS Certified Solutions Architect
"""

RESUME_PARTIAL_MATCH = """Jane Williams
jane@email.com
+1-555-987-6543

Skills
Python, SQL, Git, Excel

Experience
Junior Developer at Startup (2023-2025)
- Wrote Python scripts for data processing
- Used SQL for database queries
- 2 years development experience

Education
Bachelor of Arts in Business Administration
University of Texas, 2015-2019

Projects
Data Analysis: Analyzed sales data using Python

Certifications
None
"""

RESUME_NO_MATCH = """Bob Johnson
bob@email.com
+1-555-111-2233

Skills
Excel, PowerPoint, WordPress, Google Analytics, Facebook Ads

Experience
Marketing Coordinator at Agency (2022-2025)
- Managed social media campaigns
- Created reports in Excel

Education
Bachelor of Arts in Marketing
University of Florida, 2018-2022

Projects
Social Media Strategy: Grew followers by 200%

Certifications
Google Analytics Certification
"""

JD_TEXT = """
Job Title: Senior Software Engineer

Company: TechCorp

Required Skills:
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git, CI/CD

Preferred Skills:
GraphQL, Redis, Kafka, Terraform

Experience Required:
5+ years of experience in backend development
3+ years of experience with Python

Education Requirements:
Bachelor's degree in Computer Science or related field
Master's degree preferred

Responsibilities:
- Design and implement scalable microservices
- Lead technical architecture decisions
- Mentor junior developers
"""


def test_scoring_bugs():
    from app.services.matching_service import MatchingService, KeywordEmbeddingModel
    from app.services.resume_parser import ResumeParser
    from app.services.job_description_parser import JobDescriptionParser
    
    resume_parser = ResumeParser()
    jd_parser = JobDescriptionParser()
    
    matching_service = MatchingService(settings=None)
    matching_service.embedding_model = KeywordEmbeddingModel()
    
    # Parse all resumes and JD
    parsed_full = resume_parser.parse(RESUME_FULL_MATCH)
    parsed_partial = resume_parser.parse(RESUME_PARTIAL_MATCH)
    parsed_none = resume_parser.parse(RESUME_NO_MATCH)
    jd_parsed = jd_parser.parse(JD_TEXT)
    
    required_skills = jd_parsed.get("required_skills", [])
    preferred_skills = jd_parsed.get("preferred_skills", [])
    job_keywords = jd_parsed.get("keywords", [])
    
    logger.info("=" * 70)
    logger.info("JD PARSER OUTPUT")
    logger.info("=" * 70)
    logger.info("Required skills (%d): %s", len(required_skills), required_skills)
    logger.info("Preferred skills (%d): %s", len(preferred_skills), preferred_skills)
    logger.info("Keywords (%d): %s", len(job_keywords), job_keywords[:15])
    logger.info("Required experience: %s", jd_parsed.get("required_experience", "")[:80])
    logger.info("Education requirements: %s", jd_parsed.get("education_requirements", "")[:80])
    
    # Check for section headings in keywords
    section_phrases = ["what you will do", "basic qualifications", "the skills you bring", 
                       "go or similar", "languages)", "scripting using shell"]
    found_issues = []
    for phrase in section_phrases:
        for kw in job_keywords:
            if phrase.lower() in kw.lower():
                found_issues.append(kw)
    if found_issues:
        logger.warning("\n⚠️ Section headings found in keywords: %s", found_issues)
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 1: Empty JD skills should NOT return 100%")
    logger.info("=" * 70)
    
    # Simulate empty required/preferred skills
    matched, missing, score = matching_service._score_skills(
        resume_skills=parsed_full.get("skills", []),
        required_skills=[],
        preferred_skills=[],
    )
    logger.info("Empty JD skills -> score=%d, matched=%s, missing=%s", score, matched, missing)
    if score == 100:
        logger.error("❌ BUG: Empty JD skills returns 100%% match!")
    else:
        logger.info("✅ Empty JD skills correctly handled")
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 2: Empty JD experience should NOT return 100%")
    logger.info("=" * 70)
    
    score = matching_service._score_experience(
        parsed_full.get("experience", ""),
        "",
    )
    logger.info("Empty JD experience -> score=%d", score)
    if score == 100:
        logger.error("❌ BUG: Empty JD experience returns 100%% match!")
    else:
        logger.info("✅ Empty JD experience correctly handled")
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 3: Empty JD education should NOT return 100%")
    logger.info("=" * 70)
    
    score = matching_service._score_education(
        parsed_full.get("education", ""),
        "",
    )
    logger.info("Empty JD education -> score=%d", score)
    if score == 100:
        logger.error("❌ BUG: Empty JD education returns 100%% match!")
    else:
        logger.info("✅ Empty JD education correctly handled")
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 4: Empty JD keywords should NOT return 100%")
    logger.info("=" * 70)
    
    matched, missing, score = matching_service._score_keywords(
        RESUME_FULL_MATCH, []
    )
    logger.info("Empty JD keywords -> score=%d, matched=%s, missing=%s", score, matched, missing)
    if score == 100:
        logger.error("❌ BUG: Empty JD keywords returns 100%% match!")
    else:
        logger.info("✅ Empty JD keywords correctly handled")
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 5: Full match resume scoring")
    logger.info("=" * 70)
    
    matched, missing, skill_score = matching_service._score_skills(
        resume_skills=parsed_full.get("skills", []),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    logger.info("Resume skills: %s", parsed_full.get("skills", []))
    logger.info("JD required skills: %s", required_skills)
    logger.info("Matched: %s", matched)
    logger.info("Missing: %s", missing)
    logger.info("Skill score: %d", skill_score)
    
    exp_score = matching_service._score_experience(
        parsed_full.get("experience", ""),
        jd_parsed.get("required_experience", ""),
    )
    logger.info("Experience score: %d", exp_score)
    
    edu_score = matching_service._score_education(
        parsed_full.get("education", ""),
        jd_parsed.get("education_requirements", ""),
    )
    logger.info("Education score: %d", edu_score)
    
    all_keywords = required_skills + preferred_skills + job_keywords
    kw_matched, kw_missing, kw_score = matching_service._score_keywords(
        RESUME_FULL_MATCH, all_keywords
    )
    logger.info("Keyword score: %d", kw_score)
    logger.info("Keyword matched: %s", kw_matched[:8])
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 6: Partial match resume scoring")
    logger.info("=" * 70)
    
    matched, missing, skill_score = matching_service._score_skills(
        resume_skills=parsed_partial.get("skills", []),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    logger.info("Resume skills: %s", parsed_partial.get("skills", []))
    logger.info("Matched: %s", matched)
    logger.info("Missing: %s", missing)
    logger.info("Skill score: %d", skill_score)
    
    exp_score = matching_service._score_experience(
        parsed_partial.get("experience", ""),
        jd_parsed.get("required_experience", ""),
    )
    logger.info("Experience score: %d", exp_score)
    
    edu_score = matching_service._score_education(
        parsed_partial.get("education", ""),
        jd_parsed.get("education_requirements", ""),
    )
    logger.info("Education score: %d", edu_score)
    
    kw_matched, kw_missing, kw_score = matching_service._score_keywords(
        RESUME_PARTIAL_MATCH, all_keywords
    )
    logger.info("Keyword score: %d", kw_score)
    
    logger.info("\n" + "=" * 70)
    logger.info("TEST 7: No match resume scoring")
    logger.info("=" * 70)
    
    matched, missing, skill_score = matching_service._score_skills(
        resume_skills=parsed_none.get("skills", []),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    logger.info("Resume skills: %s", parsed_none.get("skills", []))
    logger.info("Matched: %s", matched)
    logger.info("Missing: %s", missing)
    logger.info("Skill score: %d", skill_score)
    
    exp_score = matching_service._score_experience(
        parsed_none.get("experience", ""),
        jd_parsed.get("required_experience", ""),
    )
    logger.info("Experience score: %d", exp_score)
    
    edu_score = matching_service._score_education(
        parsed_none.get("education", ""),
        jd_parsed.get("education_requirements", ""),
    )
    logger.info("Education score: %d", edu_score)
    
    kw_matched, kw_missing, kw_score = matching_service._score_keywords(
        RESUME_NO_MATCH, all_keywords
    )
    logger.info("Keyword score: %d", kw_score)
    
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info("")
    logger.info("BUGS FOUND:")
    logger.info("1. _score_skills: empty requirements -> returns 100% (should be 0 or N/A)")
    logger.info("2. _score_experience: empty job_text -> returns 100% (should be 0 or N/A)")
    logger.info("3. _score_education: empty job_text -> returns 100% (should be 0 or N/A)")
    logger.info("4. _score_keywords: empty keywords -> returns 100% (should be 0 or N/A)")
    logger.info("5. _build_score_breakdown: fixed weights, no normalization for missing components")
    logger.info("6. JD keyword extraction includes section headings and sentence fragments")


if __name__ == "__main__":
    test_scoring_bugs()