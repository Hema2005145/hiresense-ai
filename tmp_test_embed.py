from app.rag.embedding_service import EmbeddingService

if __name__ == '__main__':
    try:
        svc = EmbeddingService()
        print('Model name:', svc.model_name)
        svc._ensure_model_loaded()
        print('Loaded ok, dim=', svc.embedding_dim)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print('ERROR-TYPE', type(e).__name__, str(e))
