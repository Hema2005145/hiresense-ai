import os
import logging
from app.ai.llm_provider import GeminiProvider

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('probe_gemini')

# Read GEMINI_API_KEY from environment first, else parse backend/.env
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    env_path = os.path.join(os.path.dirname(__file__), 'backend', '.env')
    try:
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip().startswith('GEMINI_API_KEY'):
                    _, val = line.split('=', 1)
                    api_key = val.strip()
                    break
    except FileNotFoundError:
        pass

if not api_key:
    print('No GEMINI_API_KEY found in environment or backend/.env. Set GEMINI_API_KEY to run this test.')
    raise SystemExit(1)

# sanitize but do not print the key
api_key = api_key.strip()
if (api_key.startswith('"') and api_key.endswith('"')) or (api_key.startswith("'") and api_key.endswith("'")):
    api_key = api_key[1:-1]

try:
    prov = GeminiProvider(api_key=api_key, model_name='gemini-1.5-flash')
    resp = prov.generate('Reply with OK')
    print('GENIE_RESPONSE:', resp.text[:1000])
except Exception as e:
    print('GENIE_ERROR:', str(e))
    logger.exception('Gemini test failed')
