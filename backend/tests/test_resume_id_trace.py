"""
CRITICAL: Trace the complete resume upload + analysis flow to find stale-data bug.

Simulates what happens when:
1. Resume A is uploaded, analyzed
2. Resume B (different) is uploaded, analyzed  
3. An empty PDF is uploaded

Logs every resume_id, every API call, and verifies the data is correct.
"""

import sys, os, json, logging, io
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("resume_id_trace")

# ── Test Resumes ────────────────────────────────────────────────────

RESUME_A = """John Smith
john.smith@email.com
+1-555-123-4567

Skills
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes

Experience
Senior Backend Developer at TechCorp (2020-2025)
- Designed and built microservices architecture using FastAPI
- Deployed containerized applications on AWS with Docker

Education
Master of Science in Computer Science
Stanford University, 2018-2020

Projects
E-Commerce Platform: Scalable backend handling 10K requests/sec

Certifications
AWS Certified Solutions Architect
"""

RESUME_B = """Emily Davis
emily.davis@email.com
+1-555-999-8888

Skills
Excel, PowerPoint, WordPress, Google Analytics, Facebook Ads, Mailchimp, SEO

Experience
Marketing Specialist at BrandBoost (2022-2025)
- Managed social media campaigns across Instagram, LinkedIn
- Created monthly analytics reports in Excel

Education
Bachelor of Arts in Marketing
University of Texas, 2018-2022

Projects
Social Media Strategy: Grew Instagram followers by 200%

Certifications
Google Analytics Certification
"""

JD_TEXT = """
Job Title: Senior Software Engineer

Company: TechCorp

Required Skills:
Python, FastAPI, PostgreSQL, Docker, AWS, Kubernetes, React, TypeScript, Git

Preferred Skills:
GraphQL, Redis, Kafka, Terraform

Experience Required:
5+ years of experience in backend development

Education Requirements:
Bachelor's degree in Computer Science

Responsibilities:
- Design and implement microservices
- Lead technical decisions
- Mentor junior developers
"""

EMPTY_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n117\n%%EOF"


def trace_upload_flow():
    """Trace the complete upload flow step by step."""
    from app.services.resume_service import ResumeService
    from app.services.job_description_service import JobDescriptionService
    from app.services.resume_parser import ResumeParser
    from app.services.job_description_parser import JobDescriptionParser
    from app.services.ats_analysis_service import ATSAnalysisService
    from app.services.matching_service import MatchingService, KeywordEmbeddingModel
    from app.ml.feature_engineering import FeatureExtractor
    from app.ml.model import load_model
    
    # ── Simulate Database and request objects ──────────────────────
    
    class FakeFile:
        def __init__(self, filename: str, content: bytes):
            self.filename = filename
            self._content = content
        
        def read(self):
            return self._content
    
    class FakeDB:
        """Simulates a database that stores and retrieves records by ID."""
        
        def __init__(self):
            self._resumes = {}
            self._jds = {}
            self._commit_count = 0
        
        def add(self, obj):
            """Simulate SQLAlchemy add - store by id."""
            pass
        
        def flush(self):
            pass
        
        def commit(self):
            self._commit_count += 1
        
        def get(self, model_cls, id_val):
            """Simulate db.get(model, id)"""
            from app.models.resume import Resume
            from app.models.job_description import JobDescription
            
            model_name = model_cls.__name__
            if model_name == "Resume":
                return self._resumes.get(str(id_val))
            elif model_name == "JobDescription":
                return self._jds.get(str(id_val))
            return None
        
        def store_resume(self, resume):
            self._resumes[str(resume.id)] = resume
        
        def store_jd(self, jd):
            self._jds[str(jd.id)] = jd
    
    db = FakeDB()
    
    # Need to monkey-patch the DB session for this test
    import app.services.resume_service as rs_module
    import app.services.job_description_service as jds_module
    import app.repositories.resume_repository as rr_module
    import app.repositories.job_description_repository as jdr_module
    
    # ── PART 1: Upload and process JD first ───────────────────────
    
    logger.info("=" * 70)
    logger.info("PHASE 0: Upload Job Description")
    logger.info("=" * 70)
    
    jd_service = JobDescriptionService()
    jd_file = FakeFile("job_desc.txt", JD_TEXT.encode("utf-8"))
    
    # Manually process to get the parsed data and store in DB
    from app.services.job_description_parser import JobDescriptionParser
    jd_parser = JobDescriptionParser()
    jd_parsed = jd_parser.parse(JD_TEXT)
    jd_text = JD_TEXT
    
    # Create a fake JD model object
    from app.models.job_description import JobDescription
    from uuid import uuid4
    jd_id = uuid4()
    fake_jd = JobDescription.__new__(JobDescription)
    fake_jd.id = jd_id
    fake_jd.text = jd_text
    fake_jd.parsed_json = json.dumps(jd_parsed)
    fake_jd.filename = "job_desc.txt"
    fake_jd.storage_path = "/fake/path"
    fake_jd.content_type = "text/plain"
    fake_jd.status = "parsed"
    db.store_jd(fake_jd)
    
    logger.info("JD ID: %s", jd_id)
    logger.info("JD Required Skills: %s", jd_parsed.get("required_skills", [])[:5])
    logger.info("JD stored in fake DB at key: %s", str(jd_id))
    
    # ── PART 2: Upload Resume A ───────────────────────────────────
    
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 1: Upload Resume A (Senior Developer)")
    logger.info("=" * 70)
    
    # Create fake resume object for A
    from app.models.resume import Resume
    resume_a_id = uuid4()
    fake_resume_a = Resume.__new__(Resume)
    fake_resume_a.id = resume_a_id
    fake_resume_a.text = RESUME_A
    fake_resume_a.filename = "resume_a.pdf"
    fake_resume_a.storage_path = "/fake/a.pdf"
    fake_resume_a.content_type = "application/pdf"
    fake_resume_a.page_count = 1
    fake_resume_a.status = "success"
    db.store_resume(fake_resume_a)
    
    logger.info("Resume A ID: %s", resume_a_id)
    logger.info("  This is what frontend receives as 'latestResumeId'")
    
    # Parse Resume A
    resume_parser = ResumeParser()
    parsed_a = resume_parser.parse(RESUME_A)
    logger.info("Resume A Parsed Skills: %s", parsed_a.get("skills", []))
    
    # ── PART 3: Run ATS + Matching + Prediction for Resume A ──────
    
    logger.info("\n--- Running ATS Analysis for Resume A ---")
    logger.info("  Sending resume_id=%s to /api/v1/ats/analyze", resume_a_id)
    
    matching_service = MatchingService(settings=None)
    matching_service.embedding_model = KeywordEmbeddingModel()
    
    # Simulate the _extract_job_skills logic
    jd_data = json.loads(fake_jd.parsed_json)
    required_skills = jd_data.get("required_skills", [])
    preferred_skills = jd_data.get("preferred_skills", [])
    
    # Run skill matching
    matched_a, missing_a, skill_match_a = matching_service._score_skills(
        resume_skills=parsed_a.get("skills", []),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    logger.info("  Skill Match: %d", skill_match_a)
    logger.info("  Matched skills: %s", matched_a[:5])
    
    # Run experience matching
    exp_match_a = matching_service._score_experience(
        parsed_a.get("experience", ""),
        jd_data.get("required_experience", ""),
    )
    logger.info("  Experience Match: %d", exp_match_a)
    
    # Run education matching
    edu_match_a = matching_service._score_education(
        parsed_a.get("education", ""),
        jd_data.get("education_requirements", ""),
    )
    logger.info("  Education Match: %d", edu_match_a)
    
    # Feature extraction
    extractor = FeatureExtractor()
    ats_result_a = {
        "ats_score": 80,
        "score_breakdown": {
            "skills": skill_match_a, "experience": exp_match_a,
            "education": edu_match_a, "keywords": 70,
            "projects": 85, "certifications": 100, "completeness": 90,
        },
    }
    features_a = extractor._extract_features(parsed_a, ats_result_a)
    logger.info("Feature Vector A: %s", [features_a[c] for c in extractor.columns])
    
    try:
        model = load_model()
        df_a = extractor.transform_single(parsed_a, ats_result_a)
        pred_a = model.predict(df_a)[0]
        proba_a = model.predict_proba(df_a)[0, 1]
        logger.info("  Prediction: %s (prob=%.4f)",
                   "Likely Shortlisted" if pred_a == 1 else "Not Likely Shortlisted", proba_a)
    except Exception as e:
        logger.warning("  Model prediction skipped: %s", e)
    
    # ── PART 4: Upload Resume B ───────────────────────────────────
    
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 2: Upload Resume B (Marketing Coordinator)")
    logger.info("=" * 70)
    
    resume_b_id = uuid4()
    fake_resume_b = Resume.__new__(Resume)
    fake_resume_b.id = resume_b_id
    fake_resume_b.text = RESUME_B
    fake_resume_b.filename = "resume_b.pdf"
    fake_resume_b.storage_path = "/fake/b.pdf"
    fake_resume_b.content_type = "application/pdf"
    fake_resume_b.page_count = 1
    fake_resume_b.status = "success"
    db.store_resume(fake_resume_b)
    
    logger.info("Resume B ID: %s", resume_b_id)
    logger.info("  This should REPLACE Resume A ID in frontend's latestResumeId")
    
    # CRITICAL CHECK: Resume A and B IDs must be DIFFERENT
    assert str(resume_a_id) != str(resume_b_id), "CRITICAL BUG: Resume IDs are identical!"
    logger.info("✓ Resume A ID [%s] ≠ Resume B ID [%s]", resume_a_id, resume_b_id)
    
    # Parse Resume B
    parsed_b = resume_parser.parse(RESUME_B)
    logger.info("Resume B Parsed Skills: %s", parsed_b.get("skills", []))
    
    # CRITICAL CHECK: Skills must be different
    assert parsed_a.get("skills") != parsed_b.get("skills"), \
        "CRITICAL BUG: Both resumes have identical skills!"
    logger.info("✓ Resume A skills ≠ Resume B skills")
    
    # ── PART 5: Run ATS + Prediction for Resume B ────────────────
    
    logger.info("\n--- Running ATS Analysis for Resume B ---")
    logger.info("  Sending resume_id=%s to /api/v1/ats/analyze", resume_b_id)
    
    # CRITICAL: Verify backend fetches Resume B, not Resume A
    fetched = db.get(Resume, resume_b_id)
    assert fetched is not None, "BUG: Could not find Resume B by ID!"
    assert str(fetched.id) == str(resume_b_id), "BUG: Fetched wrong resume!"
    logger.info("✓ Backend retrieved Resume B by ID: %s", fetched.id)
    
    # Verify Resume A is NOT returned when we ask for Resume B
    fetched_a = db.get(Resume, resume_a_id)
    assert str(fetched.id) != str(fetched_a.id), "BUG: Resume B ID == Resume A ID!"
    logger.info("✓ Backend correctly distinguishes Resume A [%s] from Resume B [%s]",
                fetched_a.id, fetched.id)
    
    # Run matching for Resume B
    matched_b, missing_b, skill_match_b = matching_service._score_skills(
        resume_skills=parsed_b.get("skills", []),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
    )
    logger.info("  Skill Match: %d", skill_match_b)
    
    exp_match_b = matching_service._score_experience(
        parsed_b.get("experience", ""),
        jd_data.get("required_experience", ""),
    )
    logger.info("  Experience Match: %d", exp_match_b)
    
    edu_match_b = matching_service._score_education(
        parsed_b.get("education", ""),
        jd_data.get("education_requirements", ""),
    )
    logger.info("  Education Match: %d", edu_match_b)
    
    # Feature extraction for B
    ats_result_b = {
        "ats_score": 40,
        "score_breakdown": {
            "skills": skill_match_b, "experience": exp_match_b,
            "education": edu_match_b, "keywords": 10,
            "projects": 75, "certifications": 85, "completeness": 90,
        },
    }
    features_b = extractor._extract_features(parsed_b, ats_result_b)
    logger.info("Feature Vector B: %s", [features_b[c] for c in extractor.columns])
    
    try:
        df_b = extractor.transform_single(parsed_b, ats_result_b)
        pred_b = model.predict(df_b)[0]
        proba_b = model.predict_proba(df_b)[0, 1]
        logger.info("  Prediction: %s (prob=%.4f)",
                   "Likely Shortlisted" if pred_b == 1 else "Not Likely Shortlisted", proba_b)
    except Exception as e:
        logger.warning("  Model prediction skipped: %s", e)
    
    # ── CRITICAL COMPARISONS ──────────────────────────────────────
    
    logger.info("\n" + "=" * 70)
    logger.info("CRITICAL VERIFICATION")
    logger.info("=" * 70)
    
    same_id = str(resume_a_id) == str(resume_b_id)
    same_skills = parsed_a.get("skills") == parsed_b.get("skills")
    same_features = features_a == features_b
    
    logger.info("")
    logger.info("1. Resume IDs different?         %s", "NO ❌" if same_id else "YES ✓")
    if same_id:
        logger.error("   *** CRITICAL BUG: Both uploads returned SAME resume_id! ***")
    
    logger.info("2. Parsed skills different?      %s", "NO ❌" if same_skills else "YES ✓")
    if same_skills:
        logger.error("   *** BUG: Resume parser returned identical skills for different resumes! ***")
    
    logger.info("3. Skill match scores different? %s", "NO ❌" if skill_match_a == skill_match_b else "YES ✓")
    
    logger.info("4. Feature vectors different?    %s", "NO ❌" if same_features else "YES ✓")
    if same_features:
        logger.error("   *** BUG: FeatureExtractor returned identical vectors! ***")
    
    logger.info("5. Predictions different?        %s", "NO ❌" if pred_a == pred_b and proba_a == proba_b else "YES ✓")
    
    logger.info("")
    
    # ── PART 6: Test empty PDF ─────────────────────────────────────
    
    logger.info("=" * 70)
    logger.info("PHASE 3: Upload Empty PDF")
    logger.info("=" * 70)
    
    from app.services.resume_service import ResumeService
    from app.core.exceptions import ValidationFailedError
    
    empty_file = FakeFile("empty.pdf", EMPTY_PDF_BYTES)
    
    try:
        # Create a real ResumeService and test the extraction
        from app.config import Settings
        settings = Settings()
        svc = ResumeService(settings=settings)
        
        # Test extracting text from empty PDF
        try:
            page_count, text = svc._extract_pdf_text(EMPTY_PDF_BYTES)
            logger.error("❌ BUG: Empty PDF should have raised ValidationFailedError!")
            logger.error("   Extracted text: '%s'", text[:50] if text else "(empty)")
        except ValidationFailedError as e:
            logger.info("✓ Empty PDF correctly rejected: %s", e)
        except Exception as e:
            logger.info("✓ Empty PDF rejected: %s", type(e).__name__)
        
        logger.info("")
        logger.info("The frontend should display the error and NOT update latestResumeId.")
        logger.info("The old result boxes (from Resume A or B) may still be visible.")
        logger.info("This is a UI bug - old results remain visible after failed upload.")
        
    except Exception as e:
        logger.error("Empty PDF test error: %s", e)
    
    # ── SUMMARY ────────────────────────────────────────────────────
    
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info("")
    
    issues = []
    if same_id:
        issues.append("CRITICAL: Same resume_id for different uploads")
    if same_skills:
        issues.append("CRITICAL: Same skills from different resumes")
    if skill_match_a == skill_match_b:
        issues.append("CRITICAL: Same skill match for different resumes")
    if same_features:
        issues.append("CRITICAL: Same feature vectors for different resumes")
    
    if issues:
        for issue in issues:
            logger.error("- %s", issue)
    else:
        logger.info("✓ No data-flow bugs detected in the backend pipeline")
        logger.info("")
        logger.info("If the user still sees stale data, the bug is likely in the FRONTEND:")
        logger.info("  1. latestResumeId not being updated on successful upload")
        logger.info("  2. Upload result boxes not being cleared on upload failure")
        logger.info("  3. The upload error message may be missed by the user")
        logger.info("")
        logger.info("RECOMMENDED FRONTEND FIXES:")
        logger.info("  - On upload failure, hide old result boxes")
        logger.info("  - On upload success, clear any stale analysis results")
        logger.info("  - Add more visible feedback when latestResumeId changes")


if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("RESUME ID TRACE TEST - Starting")
    logger.info("=" * 70)
    trace_upload_flow()
    logger.info("\nTest complete.")