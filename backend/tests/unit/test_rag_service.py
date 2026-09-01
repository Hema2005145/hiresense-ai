"""
Unit tests for the RAG (Retrieval-Augmented Generation) module.

Tests cover:
  - Document loader (PDF, TXT, MD)
  - Text splitter (chunking, overlap, edge cases)
  - Embedding service (lazy loading, dimension, error handling)
  - Vector store (add, search, save, load, clear)
  - Retrieval service (index, retrieve, format context)
  - RAG service (answer generation with mock LLM)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.ai.llm_provider import LLMProvider, LLMResponse
from app.core.exceptions import ExternalServiceError, ParsingError, UnsupportedFileTypeError
from app.rag.document_loader import load_document, load_document_from_bytes
from app.rag.embedding_service import EmbeddingService
from app.rag.rag_service import RAGService
from app.rag.retrieval_service import RetrievalService
from app.rag.text_splitter import TextSplitter, Chunk, split_text
from app.rag.vector_store import VectorStore


# ═══════════════════════════════════════════════════════════════════
#  Mock LLM Provider
# ═══════════════════════════════════════════════════════════════════

class MockLLMProvider(LLMProvider):
    """A mock LLM provider that returns a canned response."""

    def __init__(self, response_text: str = "Mock answer.") -> None:
        self._response_text = response_text
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        return LLMResponse(
            text=self._response_text,
            model="mock-model",
            provider="mock",
        )


# ═══════════════════════════════════════════════════════════════════
#  Document Loader Tests
# ═══════════════════════════════════════════════════════════════════

class TestDocumentLoader:
    def test_load_txt_file(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("Hello, world!", encoding="utf-8")
        assert load_document(file) == "Hello, world!"

    def test_load_md_file(self, tmp_path: Path) -> None:
        file = tmp_path / "readme.md"
        file.write_text("# Title\n\nSome content.", encoding="utf-8")
        result = load_document(file)
        assert "# Title" in result
        assert "Some content." in result

    def test_load_pdf_file(self, tmp_path: Path) -> None:
        """Create a minimal valid PDF and verify text extraction."""
        # Minimal PDF with "Hello PDF" text
        pdf_content = (
            b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
            b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
            b"4 0 obj<</Length 44>>stream\nBT /F1 12 Tf 100 700 Td"
            b"(Hello PDF)Tj ET\nendstream\nendobj\n"
            b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
            b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n"
            b"0000000058 00000 n \n0000000115 00000 n \n0000000266 00000 n \n"
            b"0000000363 00000 n \ntrailer<</Size 6/Root 1 0 R>>\n"
            b"startxref\n435\n%%EOF"
        )
        file = tmp_path / "test.pdf"
        file.write_bytes(pdf_content)
        result = load_document(file)
        assert isinstance(result, str)

    def test_load_from_bytes_txt(self) -> None:
        content = b"Hello from bytes!"
        result = load_document_from_bytes(content, "test.txt")
        assert result == "Hello from bytes!"

    def test_load_from_bytes_md(self) -> None:
        content = b"# Markdown from bytes"
        result = load_document_from_bytes(content, "doc.md")
        assert result == "# Markdown from bytes"

    def test_unsupported_file_type(self, tmp_path: Path) -> None:
        file = tmp_path / "test.doc"
        file.write_text("not supported")
        with pytest.raises(UnsupportedFileTypeError):
            load_document(file)

    def test_unsupported_file_type_from_bytes(self) -> None:
        with pytest.raises(UnsupportedFileTypeError):
            load_document_from_bytes(b"data", "test.doc")

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_document("/nonexistent/file.pdf")

    def test_empty_txt_file(self, tmp_path: Path) -> None:
        file = tmp_path / "empty.txt"
        file.write_text("", encoding="utf-8")
        assert load_document(file) == ""


# ═══════════════════════════════════════════════════════════════════
#  Text Splitter Tests
# ═══════════════════════════════════════════════════════════════════

class TestTextSplitter:
    def test_split_short_text_single_chunk(self) -> None:
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        chunks = splitter.split("Short text.")
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."
        assert chunks[0].index == 0

    def test_split_long_text_multiple_chunks(self) -> None:
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        text = "A " * 200  # 400 chars
        chunks = splitter.split(text)
        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_split_empty_text(self) -> None:
        splitter = TextSplitter()
        assert splitter.split("") == []
        assert splitter.split("   ") == []

    def test_split_with_metadata(self) -> None:
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        chunks = splitter.split("Some text here.", source="resume.pdf")
        assert chunks[0].metadata.get("source") == "resume.pdf"

    def test_split_respects_chunk_size(self) -> None:
        splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
        text = "Hello world. This is a longer text that should be split."
        chunks = splitter.split(text)
        assert all(len(c.text) <= 25 for c in chunks)  # slight tolerance for separator

    def test_split_overlap_less_than_size(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            TextSplitter(chunk_size=50, chunk_overlap=60)

    def test_convenience_function(self) -> None:
        chunks = split_text("Hello world.", source="test")
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world."

    def test_split_preserves_paragraph_boundaries(self) -> None:
        splitter = TextSplitter(chunk_size=30, chunk_overlap=5)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = splitter.split(text)
        # Should split at paragraph boundaries
        assert len(chunks) >= 2

    def test_chunk_index_increments(self) -> None:
        splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
        text = "Word " * 50
        chunks = splitter.split(text)
        for i, c in enumerate(chunks):
            assert c.index == i


# ═══════════════════════════════════════════════════════════════════
#  Embedding Service Tests
# ═══════════════════════════════════════════════════════════════════

class TestEmbeddingService:
    def test_default_dimension(self) -> None:
        service = EmbeddingService()
        assert service.embedding_dim == 384

    def test_embed_empty_list(self) -> None:
        service = EmbeddingService()
        result = service.embed([])
        assert result.shape == (0, 384)

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_calls_model(self, mock_transformer: MagicMock) -> None:
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        mock_model.get_sentence_embedding_dimension.return_value = 2
        mock_transformer.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        result = service.embed(["hello", "world"])

        assert result.shape == (2, 2)
        mock_model.encode.assert_called_once()

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_query_returns_1d(self, mock_transformer: MagicMock) -> None:
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2]], dtype=np.float32)
        mock_model.get_sentence_embedding_dimension.return_value = 2
        mock_transformer.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        result = service.embed_query("hello")

        assert result.shape == (2,)
        assert np.allclose(result, [0.1, 0.2])

    @patch("sentence_transformers.SentenceTransformer")
    def test_model_loaded_lazily(self, mock_transformer: MagicMock) -> None:
        """Model should not be loaded until first embed call."""
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1]], dtype=np.float32)
        mock_model.get_sentence_embedding_dimension.return_value = 1
        mock_transformer.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        assert not service._model_loaded

        service.embed(["test"])
        assert service._model_loaded

    def test_embed_raises_on_model_failure(self) -> None:
        service = EmbeddingService(model_name="nonexistent-model")
        with pytest.raises(ExternalServiceError):
            service.embed(["test"])


# ═══════════════════════════════════════════════════════════════════
#  Vector Store Tests
# ═══════════════════════════════════════════════════════════════════

class TestVectorStore:
    def test_initialization(self) -> None:
        store = VectorStore(dim=384)
        assert store.dim == 384
        assert store.size == 0

    def test_add_embeddings(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        store.add_embeddings(embeddings, ["chunk 1", "chunk 2"])
        assert store.size == 2

    def test_search_returns_results(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
        store.add_embeddings(embeddings, ["a", "b", "c"])
        results = store.search(np.array([1.0, 0.0]), k=2)
        assert len(results) == 2
        assert results[0]["text"] == "a"  # most similar
        assert "score" in results[0]

    def test_search_empty_store(self) -> None:
        store = VectorStore(dim=2)
        results = store.search(np.array([1.0, 0.0]), k=5)
        assert results == []

    def test_search_with_metadata(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
        store.add_embeddings(
            embeddings,
            ["chunk 1"],
            metadatas=[{"source": "resume.pdf"}],
        )
        results = store.search(np.array([1.0, 0.0]), k=1)
        assert results[0]["source"] == "resume.pdf"

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        store = VectorStore(dim=2, index_path=str(tmp_path / "index"))
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        store.add_embeddings(embeddings, ["a", "b"])
        store.save()

        # Load into a new store
        store2 = VectorStore(dim=2, index_path=str(tmp_path / "index"))
        loaded = store2.load()
        assert loaded is True
        assert store2.size == 2

        # Verify search works after load
        results = store2.search(np.array([1.0, 0.0]), k=1)
        assert len(results) == 1

    def test_load_nonexistent(self) -> None:
        store = VectorStore(dim=2, index_path="/nonexistent/index")
        assert store.load() is False

    def test_clear(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
        store.add_embeddings(embeddings, ["a"])
        assert store.size == 1
        store.clear()
        assert store.size == 0

    def test_add_embeddings_dimension_mismatch(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)  # dim=3
        with pytest.raises(ValueError, match="dimension"):
            store.add_embeddings(embeddings, ["a"])

    def test_add_embeddings_count_mismatch(self) -> None:
        store = VectorStore(dim=2)
        embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="must match"):
            store.add_embeddings(embeddings, ["a", "b"])  # 2 texts, 1 embedding


# ═══════════════════════════════════════════════════════════════════
#  Retrieval Service Tests
# ═══════════════════════════════════════════════════════════════════

class TestRetrievalService:
    def test_index_documents(self) -> None:
        """Verify that indexing documents populates the store."""
        service = RetrievalService()
        # Use a mock embedder to avoid loading sentence-transformers
        mock_embedder = MagicMock()
        mock_embedder.embedding_dim = 2
        mock_embedder.embed.return_value = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        service._embedder = mock_embedder
        service._store = VectorStore(dim=2)

        service.index_documents(["chunk 1", "chunk 2"])
        assert service.store.size == 2

    def test_retrieve_empty_query(self) -> None:
        service = RetrievalService()
        assert service.retrieve("") == []
        assert service.retrieve("   ") == []

    def test_retrieve_no_index(self) -> None:
        service = RetrievalService()
        mock_embedder = MagicMock()
        mock_embedder.embedding_dim = 2
        mock_embedder.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)
        service._embedder = mock_embedder
        service._store = VectorStore(dim=2)

        results = service.retrieve("test query")
        assert results == []

    def test_retrieve_with_scores_filter(self) -> None:
        service = RetrievalService()
        mock_embedder = MagicMock()
        mock_embedder.embedding_dim = 2
        mock_embedder.embed.return_value = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        mock_embedder.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)
        service._embedder = mock_embedder
        service._store = VectorStore(dim=2)

        service.index_documents(["chunk 1", "chunk 2"])
        results = service.retrieve_with_scores("test", min_score=0.5)
        assert isinstance(results, list)

    def test_format_context(self) -> None:
        service = RetrievalService()
        results = [
            {"text": "First chunk content.", "source": "resume", "score": 0.9},
            {"text": "Second chunk content.", "source": "jd", "score": 0.8},
        ]
        context = service.format_context(results, max_chars=500)
        assert "[resume]" in context
        assert "[jd]" in context
        assert "First chunk content." in context

    def test_format_context_truncation(self) -> None:
        service = RetrievalService()
        results = [
            {"text": "A" * 200, "source": "doc1", "score": 0.9},
            {"text": "B" * 200, "source": "doc2", "score": 0.8},
        ]
        context = service.format_context(results, max_chars=100)
        assert len(context) <= 150  # slight tolerance for headers

    def test_save_and_load(self, tmp_path: Path) -> None:
        service = RetrievalService()
        mock_embedder = MagicMock()
        mock_embedder.embedding_dim = 2
        mock_embedder.embed.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        service._embedder = mock_embedder
        service._store = VectorStore(dim=2, index_path=str(tmp_path / "rag_index"))

        service.index_documents(["test chunk"])
        service.save()

        service2 = RetrievalService()
        mock_embedder2 = MagicMock()
        mock_embedder2.embedding_dim = 2
        service2._embedder = mock_embedder2
        service2._store = VectorStore(dim=2, index_path=str(tmp_path / "rag_index"))
        assert service2.load() is True

    def test_clear(self) -> None:
        service = RetrievalService()
        mock_embedder = MagicMock()
        mock_embedder.embedding_dim = 2
        mock_embedder.embed.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        service._embedder = mock_embedder
        service._store = VectorStore(dim=2)

        service.index_documents(["test"])
        assert service.store.size == 1
        service.clear()
        assert service.store.size == 0


# ═══════════════════════════════════════════════════════════════════
#  RAG Service Tests
# ═══════════════════════════════════════════════════════════════════

class TestRAGService:
    def test_answer_question_returns_string(self) -> None:
        mock_llm = MockLLMProvider(response_text="Here is the answer.")
        service = RAGService(llm_provider=mock_llm)

        # Mock the retrieval to avoid loading sentence-transformers
        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = [
            {"text": "Relevant context.", "source": "resume", "score": 0.9}
        ]
        mock_retrieval.format_context.return_value = "[resume]\nRelevant context."
        service._retrieval = mock_retrieval

        answer = service.answer_question(
            resume_text="Experienced Python developer.",
            jd_text="Looking for a Python developer.",
            question="What skills are needed?",
        )
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_answer_question_no_context(self) -> None:
        mock_llm = MockLLMProvider(response_text="No context available.")
        service = RAGService(llm_provider=mock_llm)

        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = []
        service._retrieval = mock_retrieval

        answer = service.answer_question(
            resume_text="",
            jd_text="",
            question="Test?",
        )
        assert isinstance(answer, str)

    def test_generate_interview_questions(self) -> None:
        mock_llm = MockLLMProvider(
            response_text="1. Tell me about yourself.\n2. What are your strengths?"
        )
        service = RAGService(llm_provider=mock_llm)

        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = [
            {"text": "Skills: Python, FastAPI", "source": "resume", "score": 0.9}
        ]
        mock_retrieval.format_context.return_value = "[resume]\nSkills: Python, FastAPI"
        service._retrieval = mock_retrieval

        questions = service.generate_interview_questions(
            resume_text="Python developer",
            jd_text="Senior Python developer",
        )
        assert isinstance(questions, str)
        assert "1." in questions

    def test_generate_summary(self) -> None:
        mock_llm = MockLLMProvider(
            response_text="Strong candidate with relevant experience."
        )
        service = RAGService(llm_provider=mock_llm)

        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = [
            {"text": "5 years Python experience", "source": "resume", "score": 0.9}
        ]
        mock_retrieval.format_context.return_value = "[resume]\n5 years Python experience"
        service._retrieval = mock_retrieval

        summary = service.generate_summary(
            resume_text="5 years Python",
            jd_text="Senior Python",
        )
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_answer_with_company_docs(self) -> None:
        mock_llm = MockLLMProvider(response_text="Answer with company context.")
        service = RAGService(llm_provider=mock_llm)

        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = [
            {"text": "Company uses Python.", "source": "company_doc_0", "score": 0.9}
        ]
        mock_retrieval.format_context.return_value = "[company_doc_0]\nCompany uses Python."
        service._retrieval = mock_retrieval

        answer = service.answer_question(
            resume_text="Python dev",
            jd_text="Python role",
            question="What tech stack?",
            company_docs=["Company uses Python and FastAPI."],
        )
        assert isinstance(answer, str)

    def test_llm_provider_is_called(self) -> None:
        mock_llm = MockLLMProvider(response_text="Specific answer.")
        service = RAGService(llm_provider=mock_llm)

        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = [
            {"text": "Context.", "source": "resume", "score": 0.9}
        ]
        mock_retrieval.format_context.return_value = "[resume]\nContext."
        service._retrieval = mock_retrieval

        service.answer_question(
            resume_text="Test resume",
            jd_text="Test JD",
            question="Test question?",
        )
        assert mock_llm.last_prompt is not None
        assert mock_llm.last_system_prompt is not None

    def test_retrieval_property(self) -> None:
        mock_llm = MockLLMProvider()
        service = RAGService(llm_provider=mock_llm)
        assert service.retrieval is not None