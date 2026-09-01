"""
Vector store for the RAG pipeline.

Wraps FAISS (Facebook AI Similarity Search) to provide efficient
similarity search over dense embeddings. The index can be persisted
to disk and reloaded, making it suitable for indexing company
documents once and reusing them across multiple RAG queries.

Uses the IndexFlatIP (inner product) index, which is equivalent to
cosine similarity when vectors are L2-normalized (as they are by
our EmbeddingService).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.core.exceptions import ExternalServiceError

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for chunk retrieval.

    Usage::

        store = VectorStore(dim=384)
        store.add(chunks_texts, chunks_metadata)
        results = store.search(query_vector, k=5)
        store.save()
        store.load()
    """

    def __init__(self, dim: int, index_path: str | Path | None = None) -> None:
        """Initialize the vector store.

        Args:
            dim: Dimensionality of the embedding vectors (384 for the
                 default all-MiniLM-L6-v2 model).
            index_path: Path to save/load the FAISS index and metadata.
                        Defaults to ``Settings.faiss_index_path``.
        """
        self._dim = dim
        self._index_path = Path(
            index_path or get_settings().faiss_index_path
        )
        self._index: Any = None
        self._chunks: list[dict[str, Any]] = []  # metadata for each indexed chunk

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def index_path(self) -> Path:
        return self._index_path

    @property
    def size(self) -> int:
        """Number of chunks currently indexed."""
        if self._index is None:
            return 0
        return self._index.ntotal

    # ── Public API ───────────────────────────────────────────────────

    def add(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add chunks to the index (must be embedded first via
        ``EmbeddingService.embed()`` and passed as vectors).

        Note: this method expects **pre-computed embeddings**. The
        typical flow is:

            1. ``TextSplitter.split()`` → chunks
            2. ``EmbeddingService.embed()`` → vectors
            3. ``VectorStore.add_embeddings(vectors, chunks)``

        Args:
            texts: The raw text of each chunk (stored as metadata
                   for retrieval responses).
            metadatas: Optional list of metadata dicts, one per chunk.
                       If not provided, an empty dict is used for each.
        """
        self._ensure_index_initialized()

        if metadatas is None:
            metadatas = [{} for _ in texts]

        for text, meta in zip(texts, metadatas):
            self._chunks.append({"text": text, **meta})

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add pre-computed embeddings and their corresponding texts.

        Args:
            embeddings: numpy array of shape ``(n_chunks, dim)``.
            texts: The raw text of each chunk.
            metadatas: Optional metadata for each chunk.
        """
        self._ensure_index_initialized()

        if metadatas is None:
            metadatas = [{} for _ in texts]

        if embeddings.shape[0] != len(texts):
            raise ValueError(
                f"Number of embeddings ({embeddings.shape[0]}) must match "
                f"number of texts ({len(texts)})"
            )

        if embeddings.shape[1] != self._dim:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) does not match "
                f"store dimension ({self._dim})"
            )

        self._index.add(embeddings)
        for text, meta in zip(texts, metadatas):
            self._chunks.append({"text": text, **meta})

        logger.debug(
            "Added %d embeddings to index (total=%d)",
            embeddings.shape[0],
            self._index.ntotal,
        )

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for the top-k most similar chunks.

        Args:
            query_vector: A 1-D numpy array of shape ``(dim,)``.
            k: Number of results to return.

        Returns:
            A list of dicts, each containing:
                - ``text``: The chunk text.
                - ``score``: Cosine similarity score.
                - Any metadata fields attached to the chunk.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Vector store is empty — returning empty results.")
            return []

        # Ensure query vector is 2-D
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        # Limit k to available chunks
        k = min(k, self._index.ntotal)

        distances, indices = self._index.search(query_vector, k)

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue  # FAISS returns -1 for padding when k > ntotal
            chunk = self._chunks[idx].copy()
            chunk["score"] = float(dist)
            results.append(chunk)

        return results

    def save(self, path: str | Path | None = None) -> str:
        """Persist the FAISS index and chunk metadata to disk.

        Args:
            path: File path (without extension). Defaults to
                  ``Settings.faiss_index_path``.

        Returns:
            The path to the saved index file (without extension).
        """
        save_path = Path(path or self._index_path)
        os.makedirs(save_path.parent, exist_ok=True)

        # Save FAISS index
        index_file = save_path.with_suffix(".faiss")
        if self._index is not None:
            import faiss

            faiss.write_index(self._index, str(index_file))
        else:
            logger.warning("No index to save — writing empty index file.")
            import faiss

            empty_index = faiss.IndexFlatIP(self._dim)
            faiss.write_index(empty_index, str(index_file))

        # Save chunk metadata as JSON
        meta_file = save_path.with_suffix(".json")
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)

        logger.info(
            "Vector store saved: index=%s metadata=%s",
            index_file.name,
            meta_file.name,
        )

        return str(save_path)

    def load(self, path: str | Path | None = None) -> bool:
        """Load a previously saved FAISS index and metadata from disk.

        Args:
            path: File path (without extension). Defaults to
                  ``Settings.faiss_index_path``.

        Returns:
            True if the store was loaded successfully, False if files
            do not exist.
        """
        load_path = Path(path or self._index_path)
        index_file = load_path.with_suffix(".faiss")
        meta_file = load_path.with_suffix(".json")

        if not index_file.exists() or not meta_file.exists():
            logger.info("No saved vector store found at %s", load_path)
            return False

        try:
            import faiss

            self._index = faiss.read_index(str(index_file))
            with open(meta_file, "r", encoding="utf-8") as f:
                self._chunks = json.load(f)

            logger.info(
                "Vector store loaded: %d vectors from %s",
                self._index.ntotal,
                index_file.name,
            )
            return True
        except Exception as exc:
            logger.exception("Failed to load vector store from %s", load_path)
            raise ExternalServiceError(
                f"Failed to load vector store: {exc}",
                details={"path": str(load_path)},
            ) from exc

    def clear(self) -> None:
        """Reset the index and chunk metadata."""
        self._index = None
        self._chunks = []
        logger.info("Vector store cleared.")

    # ── Internal helpers ─────────────────────────────────────────────

    def _ensure_index_initialized(self) -> None:
        """Create the FAISS index if it hasn't been created yet."""
        if self._index is not None:
            return

        try:
            import faiss

            # IndexFlatIP computes inner product = cosine similarity
            # when vectors are L2-normalized (which they are).
            self._index = faiss.IndexFlatIP(self._dim)
            logger.debug("Initialized FAISS index (dim=%d)", self._dim)
        except ImportError:
            raise ExternalServiceError(
                "faiss is required for vector search. "
                "Install it with: pip install faiss-cpu",
            ) from None