"""
Embedding service for the RAG pipeline.

Wraps sentence-transformers to convert text chunks into dense vector
embeddings. The model is loaded lazily on first use (same pattern as
``PredictionService._ensure_model_loaded``) so importing this module
does not trigger a model download.

The model name is read from ``Settings.embedding_model_name``, which
defaults to ``sentence-transformers/all-MiniLM-L6-v2`` — a lightweight
model that produces 384-dimensional embeddings suitable for FAISS.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.config import get_settings
from app.core.exceptions import ExternalServiceError

logger = logging.getLogger(__name__)

# Dimension of the default all-MiniLM-L6-v2 embeddings.
# Used as a sanity check; if a different model is configured this
# constant should be updated accordingly.
DEFAULT_EMBEDDING_DIM: int = 384


class EmbeddingService:
    """Generates vector embeddings for text chunks.

    Usage::

        service = EmbeddingService()
        vectors = service.embed(["chunk 1", "chunk 2", ...])
        vector = service.embed_query("What skills does this candidate have?")
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().embedding_model_name
        self._model: Any = None
        self._model_loaded = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        """Return the expected embedding dimension.

        For the default model this is 384. If a custom model is used,
        the dimension is read from the loaded model's attribute.
        """
        if self._model_loaded:
            return self._model.get_sentence_embedding_dimension()
        return DEFAULT_EMBEDDING_DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into a 2-D numpy array.

        Args:
            texts: List of text strings to embed.

        Returns:
            A numpy array of shape ``(len(texts), embedding_dim)``.

        Raises:
            ExternalServiceError: If the embedding model fails.
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        self._ensure_model_loaded()

        try:
            embeddings = self._model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,  # L2-normalize for cosine similarity
                show_progress_bar=False,
            )
            logger.debug("Embedded %d texts (dim=%d)", len(texts), embeddings.shape[1])
            return embeddings.astype(np.float32)
        except Exception as exc:
            logger.exception("Embedding generation failed")
            raise ExternalServiceError(
                f"Failed to generate embeddings: {exc}",
                details={"model": self._model_name},
            ) from exc

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string.

        This is a convenience wrapper around ``embed()`` that handles
        the single-string case and returns a 1-D vector.

        Args:
            text: The query text.

        Returns:
            A 1-D numpy array of shape ``(embedding_dim,)``.
        """
        return self.embed([text])[0]

    def _ensure_model_loaded(self) -> None:
        """Lazy-load the sentence-transformers model on first use."""
        if self._model_loaded:
            return

        try:
            from sentence_transformers import SentenceTransformer

            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("[RAG DEBUG] Loading embedding model: %s on %s", self._model_name, device)
            try:
                self._model = SentenceTransformer(
                    self._model_name,
                    device=device,
                    model_kwargs={"low_cpu_mem_usage": False},
                )
            except Exception:
                # Fallback to standard initialization if custom model_kwargs are not accepted
                self._model = SentenceTransformer(self._model_name, device=device)

            self._model_loaded = True
            logger.info(
                "[RAG DEBUG] Embedding model loaded (dim=%d)",
                self._model.get_sentence_embedding_dimension(),
            )
        except ImportError:
            raise ExternalServiceError(
                "sentence-transformers is required for embeddings. "
                "Install it with: pip install sentence-transformers",
            )
        except Exception as exc:
            logger.exception("Failed to load embedding model")
            raise ExternalServiceError(
                f"Failed to load embedding model '{self._model_name}': {exc}",
                details={"model": self._model_name},
            ) from exc