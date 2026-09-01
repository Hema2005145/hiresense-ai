"""
Retrieval service for the RAG pipeline.

Orchestrates the retrieval step: embed the query, search the FAISS
index, and return the top-k most relevant chunks with similarity
scores. This service composes ``EmbeddingService`` and ``VectorStore``,
hiding the two-step (embed → search) flow behind a single call.
"""

from __future__ import annotations

import logging
from typing import Any

from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievalService:
    """Retrieves relevant document chunks for a query.

    Usage::

        retrieval = RetrievalService()
        results = retrieval.retrieve("What skills does this candidate have?", k=5)
        for r in results:
            print(r["text"], r["score"])
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._embedder = embedding_service or EmbeddingService()
        self._store = vector_store or VectorStore(
            dim=self._embedder.embedding_dim
        )

    @property
    def embedder(self) -> EmbeddingService:
        return self._embedder

    @property
    def store(self) -> VectorStore:
        return self._store

    # ── Index management ─────────────────────────────────────────────

    def index_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Embed and index a list of document chunks.

        This is the "add" step: it computes embeddings for all chunks
        and stores them in the FAISS index.

        Args:
            texts: List of chunk texts to index.
            metadatas: Optional metadata for each chunk (e.g. source
                       filename, chunk index).
        """
        if not texts:
            logger.warning("No texts provided for indexing — skipping.")
            return

        logger.info("[RAG DEBUG] RetrievalService.index_documents: embedding %d texts", len(texts))
        embeddings = self._embedder.embed(texts)
        logger.info("[RAG DEBUG] embeddings computed (shape=%s)", getattr(embeddings, 'shape', None))
        self._store.add_embeddings(embeddings, texts, metadatas)

        logger.info(
            "Indexed %d document chunks (dim=%d)",
            len(texts),
            self._embedder.embedding_dim,
        )

    def retrieve(
        self,
        query: str,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        logger.info("[RAG DEBUG] RetrievalService.retrieve called (query=%s, k=%d)", query[:40], k)
        """Retrieve the top-k most relevant chunks for a query.

        Args:
            query: The user's question or search query.
            k: Number of results to return (default: 5).

        Returns:
            A list of dicts, each containing:
                - ``text``: The chunk text.
                - ``score``: Cosine similarity score.
                - Any metadata fields attached to the chunk.
        """
        if not query or not query.strip():
            logger.warning("Empty query — returning empty results.")
            return []

        # Embed the query
        query_vector = self._embedder.embed_query(query)

        # Search the index
        results = self._store.search(query_vector, k=k)

        logger.debug(
            "Query '%s…' returned %d results",
            query[:50],
            len(results),
        )

        return results

    def retrieve_with_scores(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Like ``retrieve()`` but filters results below a score threshold.

        Args:
            query: The user's question or search query.
            k: Maximum number of results.
            min_score: Minimum cosine similarity score (0.0–1.0).

        Returns:
            Filtered list of results sorted by score descending.
        """
        results = self.retrieve(query, k=k)
        return [r for r in results if r.get("score", 0.0) >= min_score]

    def format_context(
        self,
        results: list[dict[str, Any]],
        max_chars: int = 4000,
    ) -> str:
        """Format retrieval results into a single context string for an
        LLM prompt.

        Args:
            results: The list of retrieved chunks.
            max_chars: Maximum total characters for the context.

        Returns:
            A formatted string containing the retrieved text, truncated
            to ``max_chars`` if necessary.
        """
        parts: list[str] = []
        total_chars = 0

        for i, r in enumerate(results, 1):
            text = r.get("text", "").strip()
            if not text:
                continue

            label = r.get("source", f"chunk {i}")
            header = f"[{label}]"

            entry = f"{header}\n{text}\n"
            entry_chars = len(entry)

            if total_chars + entry_chars > max_chars:
                # Truncate this entry to fit
                remaining = max_chars - total_chars
                if remaining > 50:  # Only include if meaningful
                    parts.append(f"{header}\n{text[:remaining]}...\n")
                break

            parts.append(entry)
            total_chars += entry_chars

        return "\n".join(parts).strip()

    # ── Persistence ──────────────────────────────────────────────────

    def save(self) -> None:
        """Persist the vector store to disk."""
        self._store.save()

    def load(self) -> bool:
        """Load a previously saved vector store from disk.

        Returns:
            True if the store was loaded successfully.
        """
        return self._store.load()

    def clear(self) -> None:
        """Clear the vector store index."""
        self._store.clear()