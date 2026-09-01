import google.genai as genai
print('has client attr:', hasattr(genai, 'client'))
try:
    print('client module dir sample:', [a for a in dir(genai.client) if not a.startswith('_')][:200])
except Exception as e:
    print('error reading client module:', e)
