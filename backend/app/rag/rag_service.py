"""
RAG service — Retrieval-Augmented Generation for HireSense AI.

This is the top-level orchestration layer that combines:
    1. Document chunking and indexing (resume + JD + company docs)
    2. Semantic retrieval of relevant chunks
    3. LLM-based answer generation using the retrieved context

It reuses the existing ``LLMProvider`` interface so that the RAG
module works with Gemini, OpenAI, or Claude without any code changes.
"""

from __future__ import annotations

import logging
from typing import Any

from app.ai.llm_provider import LLMProvider
from app.rag.embedding_service import EmbeddingService
from app.rag.retrieval_service import RetrievalService
from app.rag.text_splitter import TextSplitter, Chunk
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ── Default prompts ──────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert AI recruitment assistant for HireSense AI.
Your role is to help candidates prepare for interviews and understand
how their profile matches job requirements.

Use the provided context (resume, job description, company documents)
to answer questions accurately and helpfully.

Rules:
- Answer based ONLY on the provided context. If the context does not
  contain enough information, say so clearly.
- Be specific and reference details from the context.
- Keep answers concise but thorough.
- Do not make up information that is not in the context."""

INTERVIEW_QUESTIONS_PROMPT = """Based on the following context (resume, job description, and company documents),
generate a list of likely interview questions for this candidate.

Focus on:
1. Technical questions related to the candidate's skills and the job requirements
2. Behavioral questions based on the candidate's experience
3. Role-specific questions

Return the questions as a numbered list."""

SUMMARY_PROMPT = """Based on the following context (resume and job description),
provide a concise summary of the candidate's fit for the role.

Include:
- Overall fit assessment
- Key strengths relevant to the role
- Potential gaps or areas for development
- A recommendation on whether to proceed with this candidate"""


class RAGService:
    """Retrieval-Augmented Generation service.

    Usage::

        service = RAGService(llm_provider=llm)
        answer = service.answer_question(
            resume_text="...",
            jd_text="...",
            question="What interview topics should I prepare for?",
        )
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        retrieval_service: RetrievalService | None = None,
        text_splitter: TextSplitter | None = None,
    ) -> None:
        self._llm = llm_provider
        self._retrieval = retrieval_service or RetrievalService()
        self._splitter = text_splitter or TextSplitter()

    @property
    def retrieval(self) -> RetrievalService:
        return self._retrieval

    # ── Public API ───────────────────────────────────────────────────

    def answer_question(
        self,
        resume_text: str,
        jd_text: str,
        question: str,
        company_docs: list[str] | None = None,
        *,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> str:
        logger.info("[RAG DEBUG] RAGService.answer_question started")
        """Answer a question using RAG over the resume, JD, and optional
        company documents.

        Args:
            resume_text: Full text of the candidate's resume.
            jd_text: Full text of the job description.
            question: The user's question.
            company_docs: Optional list of company document texts.
            temperature: LLM temperature (0.0–1.0).
            max_output_tokens: Maximum tokens in the generated answer.

        Returns:
            The generated answer string.
        """
        # 1. Index the documents
        logger.info("[RAG DEBUG] building and indexing context")
        context = self._build_and_index_context(resume_text, jd_text, company_docs)
        logger.info("[RAG DEBUG] context built and indexed")

        # 2. Retrieve relevant chunks
        logger.info("[RAG DEBUG] retrieval started")
        results = self._retrieval.retrieve(question, k=5)
        logger.info("[RAG DEBUG] retrieval completed (%d results)", len(results))

        if not results:
            logger.info("No relevant chunks found — answering without context.")
            return self._generate_without_context(question, temperature, max_output_tokens)

        # 3. Format context for the LLM
        formatted_context = self._retrieval.format_context(results)

        # 4. Build prompt and generate
        prompt = self._build_qa_prompt(question, formatted_context, context)
        logger.info("[RAG DEBUG] Gemini generation started")
        response = self._llm.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        logger.info("[RAG DEBUG] Gemini generation completed")

        logger.info(
            "RAG answer generated (provider=%s, model=%s, context_chunks=%d)",
            response.provider,
            response.model,
            len(results),
        )

        return response.text

    def generate_interview_questions(
        self,
        resume_text: str,
        jd_text: str,
        company_docs: list[str] | None = None,
        *,
        temperature: float = 0.4,
        max_output_tokens: int = 2048,
    ) -> str:
        """Generate likely interview questions for the candidate.

        Args:
            resume_text: Full text of the candidate's resume.
            jd_text: Full text of the job description.
            company_docs: Optional list of company document texts.
            temperature: LLM temperature.
            max_output_tokens: Maximum tokens in the generated response.

        Returns:
            A numbered list of interview questions.
        """
        context = self._build_and_index_context(resume_text, jd_text, company_docs)

        # Retrieve the most relevant chunks for interview prep
        results = self._retrieval.retrieve(
            "skills experience job requirements responsibilities",
            k=8,
        )
        formatted_context = self._retrieval.format_context(results)

        prompt = (
            f"Context (Resume, Job Description, Company Documents):\n"
            f"{formatted_context}\n\n"
            f"{INTERVIEW_QUESTIONS_PROMPT}"
        )

        response = self._llm.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        return response.text

    def generate_summary(
        self,
        resume_text: str,
        jd_text: str,
        company_docs: list[str] | None = None,
        *,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> str:
        """Generate a candidate summary and fit assessment.

        Args:
            resume_text: Full text of the candidate's resume.
            jd_text: Full text of the job description.
            company_docs: Optional list of company document texts.
            temperature: LLM temperature.
            max_output_tokens: Maximum tokens in the generated response.

        Returns:
            A summary string with fit assessment and recommendation.
        """
        context = self._build_and_index_context(resume_text, jd_text, company_docs)

        results = self._retrieval.retrieve(
            "summary qualifications experience skills match",
            k=8,
        )
        formatted_context = self._retrieval.format_context(results)

        prompt = (
            f"Context (Resume, Job Description, Company Documents):\n"
            f"{formatted_context}\n\n"
            f"{SUMMARY_PROMPT}"
        )

        response = self._llm.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        return response.text

    # ── Internal helpers ─────────────────────────────────────────────

    def _build_and_index_context(
        self,
        resume_text: str,
        jd_text: str,
        company_docs: list[str] | None = None,
    ) -> str:
        """Chunk and index all documents, returning a combined context
        string for reference.

        Steps:
            1. Clear the vector store.
            2. Chunk resume, JD, and company docs.
            3. Embed and index all chunks.
            4. Return a combined plain-text context.
        """
        self._retrieval.clear()

        all_chunks: list[Chunk] = []
        combined_parts: list[str] = []

        # Resume
        if resume_text:
            resume_chunks = self._splitter.split(
                resume_text, source="resume"
            )
            all_chunks.extend(resume_chunks)
            combined_parts.append(f"=== RESUME ===\n{resume_text}")

        # Job Description
        if jd_text:
            jd_chunks = self._splitter.split(
                jd_text, source="job_description"
            )
            all_chunks.extend(jd_chunks)
            combined_parts.append(f"=== JOB DESCRIPTION ===\n{jd_text}")

        # Company documents
        if company_docs:
            for i, doc_text in enumerate(company_docs):
                if doc_text:
                    doc_chunks = self._splitter.split(
                        doc_text, source=f"company_doc_{i}"
                    )
                    all_chunks.extend(doc_chunks)
                    combined_parts.append(
                        f"=== COMPANY DOCUMENT {i + 1} ===\n{doc_text}"
                    )

        if not all_chunks:
            logger.warning("No document content provided to RAG service.")
            return ""

        # Index all chunks
        texts = [c.text for c in all_chunks]
        metadatas = [c.metadata for c in all_chunks]
        self._retrieval.index_documents(texts, metadatas)

        logger.info(
            "Indexed %d chunks from %d sources",
            len(all_chunks),
            1 + (1 if jd_text else 0) + (len(company_docs) if company_docs else 0),
        )

        return "\n\n".join(combined_parts)

    def _build_qa_prompt(
        self,
        question: str,
        formatted_context: str,
        full_context: str,
    ) -> str:
        """Build the QA prompt with retrieved context."""
        return (
            f"Context from Resume, Job Description, and Company Documents:\n"
            f"{formatted_context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Please answer the question based on the context above. "
            f"If the context does not contain enough information to answer "
            f"fully, state what you know and what is missing."
        )

    def _generate_without_context(
        self,
        question: str,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        """Fallback: answer without retrieval context."""
        prompt = (
            f"The user asked: {question}\n\n"
            f"Please provide a helpful response about interview preparation "
            f"or career advice. Note that no specific resume or job "
            f"description context is available."
        )
        response = self._llm.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return response.text