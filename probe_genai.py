import inspect
import google.genai as genai
print('module attributes:', [a for a in dir(genai) if not a.startswith('_')])
client_cls = getattr(genai, 'TextGenerationClient', None)
print('client_cls:', client_cls)
if client_cls:
    try:
        print('init sig:', inspect.signature(client_cls))
    except Exception as e:
        print('signature not available:', e)
    try:
        src = inspect.getsource(client_cls.__init__)
        print('--- source start ---')
        print('\n'.join(src.splitlines()[:200]))
        print('--- source end ---')
    except Exception as e:
        print('source not available:', e)
