import os, sys, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))
import google.genai as genai

# Load key
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    with open(os.path.join(os.path.dirname(__file__), 'backend', '.env')) as f:
        for line in f:
            if line.strip().startswith('GEMINI_API_KEY'):
                api_key = line.split('=',1)[1].strip(); break
api_key = api_key.strip()
if (api_key.startswith('"') and api_key.endswith('"')) or (api_key.startswith("'") and api_key.endswith("'")):
    api_key = api_key[1:-1]

client = genai.Client(api_key=api_key)
print('Listing models (first 50):')
try:
    pager = client.models.list()
    count=0
    for m in pager:
        count+=1
        # print name and maybe supported methods
        name = getattr(m, 'name', None)
        maybe = []
        for attr in ['supported_methods','features','type','description']:
            if hasattr(m, attr):
                maybe.append(f"{attr}={getattr(m,attr)}")
        print(count, name, ' '.join(maybe))
        if count>=50:
            break
except Exception as e:
    print('Listing models failed:', e)
    traceback.print_exc()
