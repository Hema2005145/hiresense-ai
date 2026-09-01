"""
RAG (Retrieval-Augmented Generation) module for HireSense AI.

This package provides a complete RAG pipeline that enables contextual
question-answering over resumes, job descriptions, and company documents.
It uses sentence-transformers for embeddings, FAISS for vector search,
and the existing LLMProvider interface for answer generation.

Components:
    document_loader   — Loads PDF, TXT, and Markdown documents into raw text.
    text_splitter     — Chunks text with configurable size and overlap.
    embedding_service — Generates vector embeddings via sentence-transformers.
    vector_store      — FAISS-based index for storing and retrieving chunks.
    retrieval_service — Orchestrates embed → search → return relevant chunks.
    rag_service       — Combines retrieval + LLM generation for answers.
"""

from __future__ import annotations

__version__ = "0.1.0"