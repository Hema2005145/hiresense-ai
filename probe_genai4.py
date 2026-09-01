import inspect
import google.genai.client as client_mod
print('has build:', hasattr(client_mod, 'build_google_genai_client'))
try:
    src = inspect.getsource(client_mod.build_google_genai_client)
    print('\n'.join(src.splitlines()[:400]))
except Exception as e:
    print('err', e)
