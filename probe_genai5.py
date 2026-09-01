import inspect
import google.genai.client as client_mod
import google.genai as genai
from google.genai.client import _get_google_genai_security
print('_get_google_genai_security source:')
try:
    print('\n'.join(inspect.getsource(_get_google_genai_security).splitlines()[:400]))
except Exception as e:
    print('err', e)
