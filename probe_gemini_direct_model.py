import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))
import google.genai as genai

# Load key
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    with open(os.path.join(os.path.dirname(__file__), 'backend', '.env')) as f:
        for line in f:
            if line.strip().startswith('GEMINI_API_KEY'):
                api_key = line.split('=',1)[1].strip(); break
if not api_key:
    print('No GEMINI_API_KEY found')
    raise SystemExit(1)
api_key = api_key.strip()
if (api_key.startswith('"') and api_key.endswith('"')) or (api_key.startswith("'") and api_key.endswith("'")):
    api_key = api_key[1:-1]

client = genai.Client(api_key=api_key)
model = 'models/gemini-flash-latest'
print('Using model:', model)
try:
    resp = client.models.generate_content(model=model, contents='Reply with OK')
    print('Response type:', type(resp))
    # Attempt to extract text
    text = None
    if hasattr(resp, 'candidates') and resp.candidates:
        first = resp.candidates[0]
        if hasattr(first, 'content') and hasattr(first.content, 'parts'):
            parts = [p.text for p in first.content.parts if hasattr(p, 'text')]
            text = '\n'.join(parts)
    if not text and hasattr(resp, 'text'):
        text = resp.text
    if not text and hasattr(resp, 'output_text'):
        text = resp.output_text
    print('TEXT:', text)
except Exception as e:
    print('GENIE ERROR:', e)
    import traceback
    traceback.print_exc()
