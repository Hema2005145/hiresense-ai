import os
import logging
import traceback
from importlib import import_module

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('probe_models')

# Ensure app package importable
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

try:
    import google.genai as genai
except Exception as e:
    print('Failed importing google.genai:', e)
    raise

# Load API key from env or backend/.env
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
    print('No GEMINI_API_KEY found. Cannot list models.')
    raise SystemExit(1)

api_key = api_key.strip()
if (api_key.startswith('"') and api_key.endswith('"')) or (api_key.startswith("'") and api_key.endswith("'")):
    api_key = api_key[1:-1]

print('Using API key (redacted):', api_key[:6] + '...')

try:
    client = genai.Client(api_key=api_key)
    print('Client created, calling models.list()')
    resp = client.models.list()
    print('LIST MODELS RESPONSE type:', type(resp))
    try:
        # Print a summary
        if hasattr(resp, 'models'):
            for m in resp.models[:50]:
                print('MODEL:', getattr(m, 'name', repr(m)))
        else:
            print('resp fields:', dir(resp)[:50])
            print(resp)
    except Exception as e:
        print('Error inspecting response:', e)
        traceback.print_exc()
except Exception as e:
    print('Client.models.list() failed:', e)
    traceback.print_exc()
