import inspect
import google.genai as genai
client = genai.Client(api_key='x')
print('client.models has:')
print([a for a in dir(client.models) if not a.startswith('_')][:200])
print('sig generate_content:')
print(inspect.signature(client.models.generate_content))
print('\nsource snippet:\n')
try:
    src = inspect.getsource(client.models.generate_content)
    print('\n'.join(src.splitlines()[:200]))
except Exception as e:
    print('source not available', e)
