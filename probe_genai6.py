import inspect
import google.genai.client as client_mod
src = inspect.getsource(client_mod)
lines = src.splitlines()
for i in range(min(400, len(lines))):
    print(f"{i+1:04d}: {lines[i]}")
