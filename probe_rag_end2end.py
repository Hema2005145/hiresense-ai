import os
import sys
import json
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from app.main import create_app
from app.db.session import SessionLocal
from app.models.resume import Resume
from app.models.job_description import JobDescription
from fastapi.testclient import TestClient
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('probe_rag_end2end')

# pick latest resume and job_description
session = SessionLocal()
resume = session.query(Resume).filter(Resume.status=='success').order_by(Resume.created_at.desc()).first()
jd = session.query(JobDescription).filter(JobDescription.status.in_(['parsed','parsed_success','parsed'])).order_by(JobDescription.created_at.desc()).first()

if not resume or not jd:
    print('No suitable resume or job description found in DB. Resume:', resume, 'JD:', jd)
    session.close()
    raise SystemExit(1)

resume_id = str(resume.id)
jd_id = str(jd.id)
print('Using resume_id=', resume_id, ' job_id=', jd_id)

app = create_app()
client = TestClient(app)

resp = client.post('/api/v1/rag/query', json={
    'resume_id': resume_id,
    'job_id': jd_id,
    'question': 'what are the skills that i can improve on'
}, timeout=120)

print('STATUS', resp.status_code)
try:
    print('BODY', json.dumps(resp.json(), indent=2))
except Exception:
    print('BODY', resp.text)

session.close()
