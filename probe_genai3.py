import inspect
from google.genai.client import build_google_genai_client
print('sig:', inspect.signature(build_google_genai_client))
print('\n--- doc ---\n', build_google_genai_client.__doc__)
