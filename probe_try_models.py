import os
import google.genai as genai
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    with open('backend/.env') as f:
        for line in f:
            if line.strip().startswith('GEMINI_API_KEY'):
                api_key = line.split('=',1)[1].strip(); break
api_key = api_key.strip()
if (api_key.startswith('"') and api_key.endswith('"')) or (api_key.startswith("'") and api_key.endswith("'")):
    api_key = api_key[1:-1]
client = genai.Client(api_key=api_key)
models_to_try = ['models/gemini-2.5-flash','models/gemini-2.5-pro','models/gemini-3.6-flash','models/gemini-2.5-flash-lite']
for model in models_to_try:
    print('Trying', model)
    try:
        resp = client.models.generate_content(model=model, contents='Reply with OK')
        text = None
        if hasattr(resp, 'candidates') and resp.candidates:
            first = resp.candidates[0]
            if hasattr(first, 'content') and hasattr(first.content, 'parts'):
                parts = [p.text for p in first.content.parts if hasattr(p, 'text')]
                text = '\n'.join(parts)
        if not text and hasattr(resp, 'text'):
            text = resp.text
        print('Model', model, 'returned:', text[:200] if text else resp)
        break
    except Exception as e:
        print('Model', model, 'failed with', type(e), e)
