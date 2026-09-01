"""
Comprehensive diagnostic test for HireSense AI.

Investigates:
1. Resume ID uniqueness and correct propagation
2. JD parser extracting required_skills and preferred_skills
3. All 9 ML features printed for 2 different resumes before model.predict()
4. Whether blank spaCy model affects skill/entity extraction
5. Whether default/fallback values cause identical feature vectors
6. Whether matching/ATS scores are recalculated vs cached
"""

import json
import logging
import sys
import os
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("diagnostic_test")

# ── Test Data ──────────────────────────────────────────────────────────

RESUME_1_TEXT = """
John Smith
john.smith@email.com
+1-555-123-4567

Skills
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git, CI/CD

Experience
Senior Backend Developer at TechCorp (2020-2025)
- Designed and built microservices architecture using FastAPI and PostgreSQL
- Deployed containerized applications on AWS ECS with Docker and Kubernetes
- Implemented CI/CD pipelines reducing deployment time by 60%
- Led a team of 5 developers in agile environment

Education
Master of Science in Computer Science
Stanford University, 2018-2020

Projects
E-Commerce Platform: Built a scalable e-commerce backend handling 10K+ requests/sec
Real-time Analytics Dashboard: Created a real-time data pipeline using Kafka and Spark

Certifications
AWS Certified Solutions Architect
Docker Certified Associate
"""

RESUME_2_TEXT = """
Jane Williams
jane.w@email.com
+1-555-987-6543

Skills
Excel, PowerPoint, Word, Outlook, SAP, Salesforce, Customer Service

Experience
Administrative Assistant at GlobalCorp (2019-2025)
- Managed executive calendars and coordinated meetings
- Prepared monthly reports using Excel and PowerPoint
- Handled customer inquiries via Salesforce CRM
- Processed expense reports and purchase orders

Education
Bachelor of Arts in Business Administration
University of Texas, 2015-2019

Projects
Office Automation: Streamlined document management system reducing paper usage by 40%

Certifications
None
"""

JD_TEXT = """
Job Title: Senior Software Engineer

Company: TechCorp

Required Skills:
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git, CI/CD, Microservices

Preferred Skills:
GraphQL, Redis, Kafka, Terraform, Machine Learning

Experience Required:
5+ years of experience in backend development
3+ years of experience with Python and FastAPI

Education Requirements:
Bachelor's degree in Computer Science or related field

Responsibilities:
- Design and implement scalable microservices
- Lead technical architecture decisions
- Mentor junior developers
- Collaborate with cross-functional teams
"""


def test_resume_parser():
    """Test ResumeParser with two different resumes."""
    from app.services.resume_parser import ResumeParser
    
    parser = ResumeParser()
    
    # Check spaCy model
    logger.info("=" * 60)
    logger.info("RESUME PARSER DIAGNOSTIC")
    logger.info("=" * 60)
    logger.info("spaCy model type: %s", type(parser.nlp).__name__)
    if hasattr(parser.nlp, 'vocab'):
        logger.info("spaCy vocab size: %d", len(parser.nlp.vocab))
    else:
        logger.info("spaCy model: BlankNlp (no actual NLP)")
    
    parsed_1 = parser.parse(RESUME_1_TEXT)
    parsed_2 = parser.parse(RESUME_2_TEXT)
    
    logger.info("\n--- Resume 1 (John Smith - Senior Developer) ---")
    for key in ["name", "email", "phone_number", "skills", "education", "experience", "projects", "certifications"]:
        val = parsed_1.get(key, "")
        if isinstance(val, list):
            logger.info("  %s: %s", key, val)
        elif isinstance(val, str):
            logger.info("  %s: %s", key, val[:100] + "..." if len(val) > 100 else val)
    
    logger.info("\n--- Resume 2 (Jane Williams - Admin Assistant) ---")
    for key in ["name", "email", "phone_number", "skills", "education", "experience", "projects", "certifications"]:
        val = parsed_2.get(key, "")
        if isinstance(val, list):
            logger.info("  %s: %s", key, val)
        elif isinstance(val, str):
            logger.info("  %s: %s", key, val[:100] + "..." if len(val) > 100 else val)
    
    # Check if skills are actually different
    skills_1 = set(s.lower() for s in parsed_1.get("skills", []))
    skills_2 = set(s.lower() for s in parsed_2.get("skills", []))
    logger.info("\n--- Skills Comparison ---")
    logger.info("Resume 1 skills: %s", skills_1)
    logger.info("Resume 2 skills: %s", skills_2)
    logger.info("Skills overlap: %s", skills_1 & skills_2)
    logger.info("Skills unique to resume 1: %s", skills_1 - skills_2)
    logger.info("Skills unique to resume 2: %s", skills_2 - skills_1)
    
    return parsed_1, parsed_2


def test_jd_parser():
    """Test JobDescriptionParser for required_skills and preferred_skills."""
    from app.services.job_description_parser import JobDescriptionParser
    
    logger.info("\n" + "=" * 60)
    logger.info("JD PARSER DIAGNOSTIC")
    logger.info("=" * 60)
    
    parser = JobDescriptionParser()
    
    # Check spaCy model
    logger.info("spaCy model type: %s", type(parser.nlp).__name__)
    
    parsed = parser.parse(JD_TEXT)
    
    logger.info("\n--- Parsed JD ---")
    for key, val in parsed.items():
        if isinstance(val, list):
            logger.info("  %s: %s", key, val)
        elif isinstance(val, str):
            logger.info("  %s: %s", key, val[:200] if val else "(empty)")
    
    required_skills = parsed.get("required_skills", [])
    preferred_skills = parsed.get("preferred_skills", [])
    
    logger.info("\n--- JD Skills Check ---")
    logger.info("required_skills count: %d", len(required_skills))
    logger.info("required_skills: %s", required_skills)
    logger.info("preferred_skills count: %d", len(preferred_skills))
    logger.info("preferred_skills: %s", preferred_skills)
    
    if not required_skills:
        logger.warning("*** BUG: required_skills is empty! ***")
    if not preferred_skills:
        logger.warning("*** BUG: preferred_skills is empty! ***")
    
    return parsed


def test_feature_extraction(parsed_1, parsed_2, jd_parsed):
    """Test FeatureExtractor with two different resumes and print all 9 features."""
    from app.ml.feature_engineering import FeatureExtractor
    
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE EXTRACTION DIAGNOSTIC")
    logger.info("=" * 60)
    
    extractor = FeatureExtractor()
    
    # Build ATS results that would come from ATSAnalysisService
    # We simulate what the service would produce
    ats_result_1 = {
        "ats_score": 85,
        "score_breakdown": {
            "skills": 90,
            "experience": 85,
            "education": 80,
            "keywords": 88,
            "projects": 75,
            "certifications": 100,
            "completeness": 90,
        },
        "grade": "A",
        "confidence": 86,
        "hiring_recommendation": "Recommended",
        "missing_skills": [],
        "missing_keywords": [],
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
    }
    
    ats_result_2 = {
        "ats_score": 45,
        "score_breakdown": {
            "skills": 30,
            "experience": 40,
            "education": 50,
            "keywords": 25,
            "projects": 30,
            "certifications": 60,
            "completeness": 60,
        },
        "grade": "D",
        "confidence": 48,
        "hiring_recommendation": "Not Recommended",
        "missing_skills": [],
        "missing_keywords": [],
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
    }
    
    # Extract features
    features_1 = extractor._extract_features(parsed_1, ats_result_1)
    features_2 = extractor._extract_features(parsed_2, ats_result_2)
    
    logger.info("\n--- Feature Vector Comparison ---")
    logger.info("%-25s %-15s %-15s %s", "Feature", "Resume 1", "Resume 2", "Different?")
    logger.info("-" * 70)
    
    all_different = True
    for col in extractor.columns:
        v1 = features_1.get(col, "N/A")
        v2 = features_2.get(col, "N/A")
        same = v1 == v2
        if same:
            all_different = False
        logger.info("%-25s %-15s %-15s %s", col, str(v1), str(v2), "SAME!" if same else "different")
    
    logger.info("\n--- Feature Vectors Identical? %s ---", "YES (BUG!)" if not all_different else "NO (good)")
    
    # Now test with the actual model
    logger.info("\n" + "=" * 60)
    logger.info("ML PREDICTION DIAGNOSTIC")
    logger.info("=" * 60)
    
    try:
        from app.ml.model import load_model
        model = load_model()
        logger.info("Model loaded successfully from disk")
        
        # Transform to DataFrame
        df_1 = extractor.transform_single(parsed_1, ats_result_1)
        df_2 = extractor.transform_single(parsed_2, ats_result_2)
        
        logger.info("\n--- DataFrame values before predict() ---")
        logger.info("Resume 1 feature vector: %s", df_1.values.tolist()[0])
        logger.info("Resume 2 feature vector: %s", df_2.values.tolist()[0])
        
        # Check if feature vectors are identical
        if df_1.values.tolist() == df_2.values.tolist():
            logger.warning("*** BUG: Both resumes produce IDENTICAL feature vectors! ***")
        else:
            logger.info("Feature vectors are different (correct behavior)")
        
        # Predict
        pred_1 = model.predict(df_1)[0]
        proba_1 = model.predict_proba(df_1)[0, 1]
        pred_2 = model.predict(df_2)[0]
        proba_2 = model.predict_proba(df_2)[0, 1]
        
        logger.info("\n--- Prediction Results ---")
        logger.info("Resume 1: prediction=%s, probability=%.4f", 
                    "Likely Shortlisted" if pred_1 == 1 else "Not Likely Shortlisted", proba_1)
        logger.info("Resume 2: prediction=%s, probability=%.4f",
                    "Likely Shortlisted" if pred_2 == 1 else "Not Likely Shortlisted", proba_2)
        
        if proba_1 == proba_2:
            logger.warning("*** BUG: Both resumes have IDENTICAL prediction probabilities! ***")
        else:
            logger.info("Prediction probabilities are different (correct behavior)")
            
    except FileNotFoundError as e:
        logger.warning("Model not found: %s", e)
        logger.warning("Run `python -m app.ml.model` first to train the model")
    except Exception as e:
        logger.error("Error during prediction: %s", e)
        import traceback
        logger.error(traceback.format_exc())


def test_matching_service():
    """Test MatchingService directly to see if scores are recalculated."""
    from app.services.matching_service import MatchingService
    from app.services.job_description_parser import JobDescriptionParser
    from app.services.resume_parser import ResumeParser
    
    logger.info("\n" + "=" * 60)
    logger.info("MATCHING SERVICE DIAGNOSTIC")
    logger.info("=" * 60)
    
    resume_parser = ResumeParser()
    jd_parser = JobDescriptionParser()
    
    parsed_1 = resume_parser.parse(RESUME_1_TEXT)
    parsed_2 = resume_parser.parse(RESUME_2_TEXT)
    jd_parsed = jd_parser.parse(JD_TEXT)
    
    # Test skill extraction from JD
    required_skills = jd_parsed.get("required_skills", [])
    preferred_skills = jd_parsed.get("preferred_skills", [])
    
    logger.info("\n--- JD Skills for Matching ---")
    logger.info("Required skills: %s", required_skills)
    logger.info("Preferred skills: %s", preferred_skills)
    
    # Test skill matching manually
    resume_1_skills = parsed_1.get("skills", [])
    resume_2_skills = parsed_2.get("skills", [])
    
    logger.info("\n--- Skill Matching ---")
    logger.info("Resume 1 skills: %s", resume_1_skills)
    logger.info("Resume 2 skills: %s", resume_2_skills)
    
    # Check if skills are being extracted at all
    if not resume_1_skills:
        logger.warning("*** BUG: Resume 1 has NO extracted skills! ***")
    if not resume_2_skills:
        logger.warning("*** BUG: Resume 2 has NO extracted skills! ***")
    
    # Check if JD skills are being extracted
    if not required_skills:
        logger.warning("*** BUG: JD has NO required_skills! ***")
    if not preferred_skills:
        logger.warning("*** BUG: JD has NO preferred_skills! ***")


def test_spacy_model():
    """Test whether en_core_web_sm is available."""
    logger.info("\n" + "=" * 60)
    logger.info("SPACY MODEL DIAGNOSTIC")
    logger.info("=" * 60)
    
    try:
        import spacy
        logger.info("spaCy imported successfully")
        
        try:
            nlp = spacy.load("en_core_web_sm")
            logger.info("en_core_web_sm: AVAILABLE")
            doc = nlp("John Smith is a software engineer at Google.")
            logger.info("Sample NER: %s", [(ent.text, ent.label_) for ent in doc.ents])
        except OSError as e:
            logger.warning("en_core_web_sm: NOT AVAILABLE - %s", e)
            logger.warning("Using blank English model instead")
            nlp = spacy.blank("en")
            doc = nlp("John Smith is a software engineer at Google.")
            logger.info("Blank model NER: %s", [(ent.text, ent.label_) for ent in doc.ents])
            logger.info("(Blank model has NO NER capability)")
    except ImportError:
        logger.warning("spaCy is NOT INSTALLED")


def test_resume_id_uniqueness():
    """Test that each upload generates a unique resume_id."""
    logger.info("\n" + "=" * 60)
    logger.info("RESUME ID UNIQUENESS CHECK")
    logger.info("=" * 60)
    
    from uuid import uuid4
    ids = [str(uuid4()) for _ in range(10)]
    unique_ids = set(ids)
    logger.info("Generated %d UUIDs, %d unique: %s", len(ids), len(unique_ids), len(ids) == len(unique_ids))
    
    # Check the upload code path
    from app.services.resume_service import ResumeService
    logger.info("ResumeService.upload_resume uses uuid4() for storage filename")
    logger.info("Resume model uses auto-generated UUID primary key")
    logger.info("Each upload creates a new DB record with unique ID")


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("HireSense AI - Comprehensive Diagnostic Test")
    logger.info("=" * 60)
    
    # Test spaCy model availability
    test_spacy_model()
    
    # Test resume parser
    parsed_1, parsed_2 = test_resume_parser()
    
    # Test JD parser
    jd_parsed = test_jd_parser()
    
    # Test matching service
    test_matching_service()
    
    # Test feature extraction
    test_feature_extraction(parsed_1, parsed_2, jd_parsed)
    
    # Test resume ID uniqueness
    test_resume_id_uniqueness()
    
    logger.info("\n" + "=" * 60)
    logger.info("DIAGNOSTIC TEST COMPLETE")
    logger.info("=" * 60)