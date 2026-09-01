import os
import logging
from uuid import uuid4

# Ensure backend is importable
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from fastapi.testclient import TestClient
from app.main import create_app
from app.db.session import engine, SessionLocal
from app.models.base import Base
from app.models.resume import Resume
from app.models.job_description import JobDescription

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('rag_test')

# Create tables
Base.metadata.create_all(bind=engine)

# Insert a resume and job description
session = SessionLocal()
resume = Resume(
    filename='test_resume.pdf',
    storage_path='/tmp/test_resume.pdf',
    content_type='application/pdf',
    page_count=1,
    text='John Smith\nSkills\nPython, FastAPI, Docker\nExperience\n3 years',
)
jd = JobDescription(
    filename='test_jd.txt',
    storage_path='/tmp/test_jd.txt',
    content_type='text/plain',
    text='Job Title: Backend Engineer\nRequired Skills: Python, FastAPI, SQL',
    parsed_json='{}',
)
session.add(resume)
session.add(jd)
session.commit()

resume_id = str(resume.id)
jd_id = str(jd.id)
logger.info('Inserted resume %s and jd %s', resume_id, jd_id)

app = create_app()
client = TestClient(app)

resp = client.post('/api/v1/rag/query', json={
    'resume_id': resume_id,
    'job_id': jd_id,
    'question': 'what are the skills that i can improve on'
})

print('STATUS', resp.status_code)
print('BODY', resp.text)

session.close()
