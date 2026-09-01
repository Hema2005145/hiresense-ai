"""
Document loader for the RAG pipeline.

Provides a unified interface for loading text from PDF, TXT, and
Markdown files. Reuses PyMuPDF (fitz) for PDF extraction — the same
library already used by the ResumeParser — so no new dependencies
are introduced.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import IO

from app.core.exceptions import ParsingError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

# ── Supported extensions and their loaders ──────────────────────────

TEXT_EXTENSIONS: set[str] = {".txt", ".md", ".markdown"}
"""File extensions treated as plain text (no special parsing needed)."""

PDF_EXTENSIONS: set[str] = {".pdf"}
"""File extensions handled by PyMuPDF."""

SUPPORTED_EXTENSIONS: set[str] = TEXT_EXTENSIONS | PDF_EXTENSIONS


def load_document(path: str | Path) -> str:
    """Load text content from a PDF, TXT, or Markdown file.

    Args:
        path: File path as string or ``Path``.

    Returns:
        Extracted plain text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedFileTypeError: If the file extension is not supported.
        ParsingError: If the file cannot be parsed (e.g. corrupted PDF).
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    logger.info("Loading document: %s", path.name)

    if suffix in TEXT_EXTENSIONS:
        return _load_text_file(path)

    # PDF path
    return _load_pdf_file(path)


def load_document_from_bytes(content: bytes, filename: str) -> str:
    """Load text content from in-memory bytes.

    Useful when the file is already in memory (e.g. uploaded via FastAPI
    ``UploadFile``) and you want to avoid a round-trip to disk.

    Args:
        content: Raw file bytes.
        filename: Original filename (used solely for extension detection).

    Returns:
        Extracted plain text content.

    Raises:
        UnsupportedFileTypeError: If the file extension is not supported.
        ParsingError: If the content cannot be parsed.
    """
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    logger.info("Loading document from bytes: %s", filename)

    if suffix in TEXT_EXTENSIONS:
        return content.decode("utf-8", errors="replace")

    return _load_pdf_bytes(content)


# ── Internal helpers ─────────────────────────────────────────────────


def _load_text_file(path: Path) -> str:
    """Read a plain-text file (TXT, MD) as UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Fall back to latin-1 if UTF-8 fails (e.g. old .txt files
        # saved with a different encoding).
        logger.warning(
            "UTF-8 decode failed for %s, falling back to latin-1",
            path.name,
        )
        return path.read_text(encoding="latin-1")
    except OSError as exc:
        raise ParsingError(
            f"Failed to read text file: {path.name}",
            details={"path": str(path), "error": str(exc)},
        ) from exc


def _load_pdf_file(path: Path) -> str:
    """Extract text from a PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        text_parts: list[str] = []
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()

        full_text = "\n".join(text_parts).strip()
        if not full_text:
            logger.warning("PDF %s produced no extractable text.", path.name)

        return full_text
    except ImportError:
        raise ParsingError(
            "PyMuPDF (fitz) is required for PDF loading. "
            "Install it with: pip install pymupdf",
        )
    except Exception as exc:
        raise ParsingError(
            f"Failed to parse PDF: {path.name}",
            details={"path": str(path), "error": str(exc)},
        ) from exc


def _load_pdf_bytes(content: bytes) -> str:
    """Extract text from a PDF held in memory."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=content, filetype="pdf")
        text_parts: list[str] = []
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()

        full_text = "\n".join(text_parts).strip()
        if not full_text:
            logger.warning("PDF (bytes) produced no extractable text.")

        return full_text
    except ImportError:
        raise ParsingError(
            "PyMuPDF (fitz) is required for PDF loading. "
            "Install it with: pip install pymupdf",
        )
    except Exception as exc:
        raise ParsingError(
            "Failed to parse PDF from bytes.",
            details={"error": str(exc)},
        ) from exc