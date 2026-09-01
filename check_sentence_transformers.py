try:
    import sentence_transformers
    print('sentence-transformers available', sentence_transformers.__version__)
except Exception as e:
    print('sentence-transformers import failed:', type(e), e)
