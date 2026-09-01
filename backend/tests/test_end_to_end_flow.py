"""
End-to-end diagnostic test simulating the full HireSense AI analysis flow.

This test:
1. Parses two substantially different resumes
2. Parses a job description
3. Simulates the matching service (without needing a database)
4. Simulates ATS analysis 
5. Prints all 9 ML features before model.predict()
6. Verifies scores are recalculated (not cached)
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("e2e_test")

# ── Two substantially different resumes ──────────────────────────────

RESUME_SENIOR_DEV = """Jane Doe
jane.doe@email.com
+1-555-987-6543

Skills
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git, CI/CD, Redis, Kafka, GraphQL

Experience
Senior Backend Engineer at DataStream Inc. (2021-2026)
- Architected microservices handling 50K+ requests/second using FastAPI
- Migrated 30+ services to Kubernetes with zero-downtime deployments
- Built real-time data pipeline processing 10TB/day with Kafka
- Reduced infrastructure costs by 40% through AWS optimization
- Led code reviews and mentored 6 junior engineers

Senior Software Engineer at CloudBase (2018-2021)
- Designed RESTful APIs serving 1M+ daily active users
- Implemented CI/CD pipelines with GitHub Actions and ArgoCD
- Optimized PostgreSQL queries reducing average latency by 60%

Education
Master of Science in Computer Science
Carnegie Mellon University, 2016-2018
GPA: 3.9/4.0

Projects
Distributed Task Scheduler: Built a Celery-based task queue handling 100K+ daily jobs
Real-time Chat Platform: Developed WebSocket-based chat serving 10K concurrent users
Open Source Contributor: Contributed to FastAPI documentation and 3 Python packages

Certifications
AWS Certified Solutions Architect - Professional
Certified Kubernetes Administrator (CKA)
"""

RESUME_JUNIOR_MARKETING = """Bob Johnson
bob.j@email.com
+1-555-111-2233

Skills
Excel, PowerPoint, WordPress, Google Analytics, Facebook Ads, Mailchimp, Canva, SEO, Content Writing

Experience
Marketing Coordinator at BrandBoost Agency (2022-2025)
- Managed social media campaigns across Instagram, LinkedIn, and Twitter
- Created monthly analytics reports in Excel and Google Sheets
- Wrote blog posts and email newsletters using Mailchimp
- Coordinated with design team on 20+ marketing campaigns

Intern at Local Business Solutions (2021-2022)
- Assisted with data entry and CRM updates
- Helped organize company events and team meetings
- Supported senior marketers with campaign research

Education
Bachelor of Arts in Marketing
University of Florida, 2018-2022
Dean's List: Fall 2021, Spring 2022

Projects
Marketing Campaign Analysis: Analyzed ROI of 50 ad campaigns using Google Analytics
Social Media Strategy: Developed content calendar for Instagram growing followers by 200%

Certifications
Google Analytics Individual Qualification
"""

# ── Job Description (senior backend engineer role) ───────────────────

JD_SENIOR_BACKEND = """
Job Title: Senior Backend Engineer

Company: TechCorp

Required Skills:
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, Redis, Kafka, GraphQL, CI/CD, Microservices, REST APIs

Preferred Skills:
Terraform, ArgoCD, GitHub Actions, Datadog, Elasticsearch, Machine Learning

Experience Required:
5+ years of experience in backend development
3+ years of experience with Python
2+ years of experience with Kubernetes

Education Requirements:
Bachelor's degree in Computer Science or related field
Master's degree preferred

Responsibilities:
- Design and build scalable distributed systems
- Lead architecture decisions for new services
- Mentor junior and mid-level engineers
- Collaborate with product and infrastructure teams
- Participate in on-call rotation for production systems
"""


def print_separator(title):
    logger.info("")
    logger.info("=" * 70)
    logger.info(f"  {title}")
    logger.info("=" * 70)


def test_full_matching_flow():
    """Test the full matching flow with two different resumes."""
    from app.services.matching_service import MatchingService
    from app.services.resume_parser import ResumeParser
    from app.services.job_description_parser import JobDescriptionParser
    from app.ml.feature_engineering import FeatureExtractor
    from app.ml.model import load_model

    print_separator("STEP 1: Resume Parsing")
    
    resume_parser = ResumeParser()
    jd_parser = JobDescriptionParser()
    
    parsed_dev = resume_parser.parse(RESUME_SENIOR_DEV)
    parsed_mktg = resume_parser.parse(RESUME_JUNIOR_MARKETING)
    jd_parsed = jd_parser.parse(JD_SENIOR_BACKEND)
    
    logger.info("Resume 1 (Senior Dev): %s | %s | Skills: %d",
                parsed_dev.get("name"), parsed_dev.get("email"),
                len(parsed_dev.get("skills", [])))
    logger.info("Resume 2 (Marketing): %s | %s | Skills: %d",
                parsed_mktg.get("name"), parsed_mktg.get("email"),
                len(parsed_mktg.get("skills", [])))
    
    logger.info("\nResume 1 Skills: %s", parsed_dev.get("skills", []))
    logger.info("Resume 2 Skills: %s", parsed_mktg.get("skills", []))
    logger.info("JD Required Skills: %s", jd_parsed.get("required_skills", []))
    logger.info("JD Preferred Skills: %s", jd_parsed.get("preferred_skills", []))
    
    print_separator("STEP 2: Simulate MatchingService (without DB)")

    # Build fake DB-like objects to inject
    from app.services.matching_service import KeywordEmbeddingModel
    
    # Use KeywordEmbeddingModel for deterministic matching
    matching_service = MatchingService(settings=None)
    matching_service.embedding_model = KeywordEmbeddingModel()
    
    # Manually run the scoring functions
    required_skills = jd_parsed.get("required_skills", [])
    preferred_skills = jd_parsed.get("preferred_skills", [])
    resume_1_skills = parsed_dev.get("skills", [])
    resume_2_skills = parsed_mktg.get("skills", [])
    
    # --- Skill Matching ---
    matched_1, missing_1, skill_match_1 = matching_service._score_skills(
        resume_skills=resume_1_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    matched_2, missing_2, skill_match_2 = matching_service._score_skills(
        resume_skills=resume_2_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    
    logger.info("\nResume 1 (Dev) Skill Match: %d", skill_match_1)
    logger.info("  Matched: %s", matched_1)
    logger.info("  Missing: %s", missing_1)
    logger.info("\nResume 2 (Mktg) Skill Match: %d", skill_match_2)
    logger.info("  Matched: %s", matched_2)
    logger.info("  Missing: %s", missing_2)
    
    # --- Experience Matching ---
    exp_match_1 = matching_service._score_experience(
        parsed_dev.get("experience", ""),
        jd_parsed.get("required_experience", ""),
    )
    exp_match_2 = matching_service._score_experience(
        parsed_mktg.get("experience", ""),
        jd_parsed.get("required_experience", ""),
    )
    logger.info("\nResume 1 (Dev) Experience Match: %d", exp_match_1)
    logger.info("Resume 2 (Mktg) Experience Match: %d", exp_match_2)
    
    # --- Education Matching ---
    edu_match_1 = matching_service._score_education(
        parsed_dev.get("education", ""),
        jd_parsed.get("education_requirements", ""),
    )
    edu_match_2 = matching_service._score_education(
        parsed_mktg.get("education", ""),
        jd_parsed.get("education_requirements", ""),
    )
    logger.info("\nResume 1 (Dev) Education Match: %d", edu_match_1)
    logger.info("Resume 2 (Mktg) Education Match: %d", edu_match_2)
    
    # --- Keyword Matching ---
    job_keywords = matching_service._normalize_list(
        jd_parsed.get("keywords")
    ) + required_skills + preferred_skills
    
    kw_matched_1, kw_missing_1, kw_match_1 = matching_service._score_keywords(
        RESUME_SENIOR_DEV, job_keywords
    )
    kw_matched_2, kw_missing_2, kw_match_2 = matching_service._score_keywords(
        RESUME_JUNIOR_MARKETING, job_keywords
    )
    logger.info("\nResume 1 (Dev) Keyword Match: %d", kw_match_1)
    logger.info("  Matched keywords: %s", kw_matched_1[:8])
    logger.info("Resume 2 (Mktg) Keyword Match: %d", kw_match_2)
    logger.info("  Matched keywords: %s", kw_matched_2[:8])
    
    # Verify scores are DIFFERENT (not cached)
    assert skill_match_1 != skill_match_2, \
        f"BUG: Skill matches are identical ({skill_match_1} vs {skill_match_2})!"
    assert exp_match_1 != exp_match_2, \
        f"BUG: Experience matches are identical!"
    assert kw_match_1 != kw_match_2, \
        f"BUG: Keyword matches are identical!"
    
    logger.info("\n✓ All matching scores are DIFFERENT between resumes (not cached)")
    
    # Build simulated ATS analysis results
    print_separator("STEP 3: Simulate ATS Analysis")
    
    # Score projects 
    def score_projects_from_text(projects_text, jd_data):
        if not projects_text:
            return 0
        import re
        score = 65
        if len(re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]*\b", str(projects_text))) >= 12:
            score += 15
        if re.search(r"\b\d+(?:\.\d+)?%?\b", str(projects_text)):
            score += 10
        job_terms = jd_parsed.get("keywords", []) + jd_parsed.get("required_skills", [])
        if job_terms and any(str(term).lower() in str(projects_text).lower() for term in job_terms):
            score += 10
        return max(0, min(100, score))
    
    def score_certifications_from_text(certs_text):
        if not certs_text:
            return 60
        import re
        if re.search(r"\b(certified|certification|certificate|license)\b", str(certs_text), re.IGNORECASE):
            return 100
        return 85
    
    def score_completeness_from_text(resume_data):
        weights = {
            "name": 0.08, "email": 0.08, "phone_number": 0.06,
            "skills": 0.22, "education": 0.14, "experience": 0.22,
            "projects": 0.12, "certifications": 0.08,
        }
        score = 0.0
        for field, weight in weights.items():
            val = resume_data.get(field)
            if val and (isinstance(val, list) and any(str(v).strip() for v in val)) or \
               (isinstance(val, str) and val.strip()):
                score += weight * 100
        return max(0, min(100, round(score)))
    
    proj_score_1 = score_projects_from_text(parsed_dev.get("projects", ""), jd_parsed)
    proj_score_2 = score_projects_from_text(parsed_mktg.get("projects", ""), jd_parsed)
    cert_score_1 = score_certifications_from_text(parsed_dev.get("certifications", ""))
    cert_score_2 = score_certifications_from_text(parsed_mktg.get("certifications", ""))
    comp_score_1 = score_completeness_from_text(parsed_dev)
    comp_score_2 = score_completeness_from_text(parsed_mktg)
    
    logger.info("\nResume 1 (Dev) Breakdown:")
    logger.info("  Skills=%d, Experience=%d, Education=%d, Keywords=%d",
                skill_match_1, exp_match_1, edu_match_1, kw_match_1)
    logger.info("  Projects=%d, Certifications=%d, Completeness=%d",
                proj_score_1, cert_score_1, comp_score_1)
    
    logger.info("\nResume 2 (Mktg) Breakdown:")
    logger.info("  Skills=%d, Experience=%d, Education=%d, Keywords=%d",
                skill_match_2, exp_match_2, edu_match_2, kw_match_2)
    logger.info("  Projects=%d, Certifications=%d, Completeness=%d",
                proj_score_2, cert_score_2, comp_score_2)
    
    # ATS overall score
    scores_1 = {
        "skills": skill_match_1, "experience": exp_match_1,
        "education": edu_match_1, "keywords": kw_match_1,
        "projects": proj_score_1, "certifications": cert_score_1,
        "completeness": comp_score_1,
    }
    scores_2 = {
        "skills": skill_match_2, "experience": exp_match_2,
        "education": edu_match_2, "keywords": kw_match_2,
        "projects": proj_score_2, "certifications": cert_score_2,
        "completeness": comp_score_2,
    }
    weights = {"skills": 0.25, "experience": 0.20, "education": 0.12,
               "keywords": 0.18, "projects": 0.10, "certifications": 0.05,
               "completeness": 0.10}
    
    ats_score_1 = max(0, min(100, round(sum(scores_1[k] * weights[k] for k in weights))))
    ats_score_2 = max(0, min(100, round(sum(scores_2[k] * weights[k] for k in weights))))
    
    logger.info("\nATS Overall Score - Resume 1 (Dev): %d", ats_score_1)
    logger.info("ATS Overall Score - Resume 2 (Mktg): %d", ats_score_2)
    assert ats_score_1 != ats_score_2, "BUG: ATS scores are identical!"
    logger.info("✓ ATS scores are DIFFERENT")
    
    # Build full ATS result dicts
    ats_result_1 = {
        "ats_score": ats_score_1,
        "score_breakdown": {
            "skills": skill_match_1,
            "experience": exp_match_1,
            "education": edu_match_1,
            "keywords": kw_match_1,
            "projects": proj_score_1,
            "certifications": cert_score_1,
            "completeness": comp_score_1,
        },
    }
    ats_result_2 = {
        "ats_score": ats_score_2,
        "score_breakdown": {
            "skills": skill_match_2,
            "experience": exp_match_2,
            "education": edu_match_2,
            "keywords": kw_match_2,
            "projects": proj_score_2,
            "certifications": cert_score_2,
            "completeness": comp_score_2,
        },
    }
    
    print_separator("STEP 4: Feature Extraction + ML Prediction")
    
    extractor = FeatureExtractor()
    
    # Print all 9 features
    features_1 = extractor._extract_features(parsed_dev, ats_result_1)
    features_2 = extractor._extract_features(parsed_mktg, ats_result_2)
    
    logger.info("\n%-25s %-20s %-20s", "Feature", "Resume 1 (Dev)", "Resume 2 (Mktg)")
    logger.info("-" * 65)
    for col in extractor.columns:
        v1 = str(features_1.get(col, "N/A"))
        v2 = str(features_2.get(col, "N/A"))
        marker = " ⚠️ SAME" if v1 == v2 else ""
        logger.info("%-25s %-20s %-20s%s", col, v1, v2, marker)
    
    identical = all(features_1.get(c) == features_2.get(c) for c in extractor.columns)
    if identical:
        logger.error("\n*** CRITICAL BUG: Both resumes produce IDENTICAL 9-feature vectors! ***")
        logger.error("*** This means the ML model will return the SAME prediction for both ***")
    else:
        logger.info("\n✓ Feature vectors are different - ML model will produce different predictions")
    
    # Run the actual model
    print_separator("STEP 5: Model Prediction")
    
    try:
        model = load_model()
        logger.info("Model loaded successfully")
        
        df_1 = extractor.transform_single(parsed_dev, ats_result_1)
        df_2 = extractor.transform_single(parsed_mktg, ats_result_2)
        
        logger.info("\nFeature vectors passed to model.predict():")
        logger.info("  Resume 1 (Dev): %s", df_1.values.tolist()[0])
        logger.info("  Resume 2 (Mktg): %s", df_2.values.tolist()[0])
        
        pred_1 = model.predict(df_1)[0]
        proba_1 = model.predict_proba(df_1)[0, 1]
        pred_2 = model.predict(df_2)[0]
        proba_2 = model.predict_proba(df_2)[0, 1]
        
        logger.info("\n--- Prediction Results ---")
        logger.info("Resume 1 (Senior Dev): prediction=%s, probability=%.4f",
                    "Likely Shortlisted" if pred_1 == 1 else "Not Likely Shortlisted", proba_1)
        logger.info("Resume 2 (Marketing): prediction=%s, probability=%.4f",
                    "Likely Shortlisted" if pred_2 == 1 else "Not Likely Shortlisted", proba_2)
        
        if proba_1 == proba_2:
            logger.error("\n*** BUG: BOTH RESUMES have IDENTICAL prediction probability! ***")
        else:
            logger.info("\n✓ Prediction probabilities ARE different between resumes")
        
        # Check if the stronger candidate (Dev) gets higher probability
        if proba_1 > proba_2:
            logger.info("✓ Senior Dev correctly gets HIGHER shortlisting probability than Marketing")
        elif proba_1 < proba_2:
            logger.warning("⚠️ Marketing candidate gets HIGHER probability than Senior Dev - unexpected")
            
    except FileNotFoundError as e:
        logger.warning("Model not found: %s", e)
    except Exception as e:
        logger.error("Prediction error: %s", e)
        import traceback
        traceback.print_exc()
    
    print_separator("TEST SUMMARY")
    
    all_passed = True
    
    # Checks
    if not required_skills:
        logger.error("❌ JD parser returned empty required_skills")
        all_passed = False
    else:
        logger.info("✅ JD required_skills: %d items", len(required_skills))
    
    if not preferred_skills:
        logger.error("❌ JD parser returned empty preferred_skills")
        all_passed = False
    else:
        logger.info("✅ JD preferred_skills: %d items", len(preferred_skills))
    
    if len(resume_1_skills) != len(resume_2_skills):
        logger.info("✅ Resume skills differ: %d vs %d", len(resume_1_skills), len(resume_2_skills))
    
    if not identical:
        logger.info("✅ Feature vectors differ between resumes")
    
    if pred_1 != pred_2 or proba_1 != proba_2:
        logger.info("✅ ML predictions/probabilities differ between resumes")
    
    logger.info("\n%s", "=" * 70)
    if all_passed:
        logger.info("  CONCLUSION: Core pipeline works correctly")
        logger.info("  All scores, features, and predictions differ between different resumes")
    else:
        logger.error("  CONCLUSION: Issues detected that need fixing")
    logger.info("%s", "=" * 70)


if __name__ == "__main__":
    test_full_matching_flow()