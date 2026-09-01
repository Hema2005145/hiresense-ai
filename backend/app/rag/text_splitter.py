"""
Text chunking for the RAG pipeline.

Splits large documents into smaller, overlapping chunks suitable for
embedding and retrieval. The chunk size and overlap are configurable
so they can be tuned per use case (e.g. smaller chunks for precise
Q&A, larger chunks for summarization).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ── Defaults ─────────────────────────────────────────────────────────

DEFAULT_CHUNK_SIZE: int = 512
"""Target number of characters per chunk."""

DEFAULT_CHUNK_OVERLAP: int = 64
"""Number of characters of overlap between consecutive chunks."""

SEPARATORS: list[str] = [
    "\n\n",  # Paragraph breaks (highest priority)
    "\n",    # Line breaks
    ". ",    # Sentence boundaries
    "! ",
    "? ",
    "; ",
    " ",     # Word boundaries (last resort)
]
"""Separators tried in order when splitting at a boundary."""


# ── Data structures ──────────────────────────────────────────────────


@dataclass
class Chunk:
    """A single text chunk produced by the splitter.

    Attributes:
        text: The chunk content.
        index: Zero-based position of this chunk in the document.
        metadata: Arbitrary key-value pairs attached to this chunk
            (e.g. source filename, page number).
    """

    text: str
    index: int
    metadata: dict = field(default_factory=dict)


# ── Splitter ─────────────────────────────────────────────────────────


class TextSplitter:
    """Splits text into overlapping chunks.

    Usage::

        splitter = TextSplitter(chunk_size=512, chunk_overlap=64)
        chunks = splitter.split(long_text, source="resume.pdf")
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        return self._chunk_overlap

    def split(
        self,
        text: str,
        **metadata: object,
    ) -> list[Chunk]:
        """Split ``text`` into a list of overlapping ``Chunk`` objects.

        Args:
            text: The raw document text to split.
            **metadata: Extra key-value pairs attached to every chunk
                (e.g. ``source="resume.pdf"``).

        Returns:
            A list of ``Chunk`` objects in document order.
        """
        if not text or not text.strip():
            logger.warning("Received empty text — returning no chunks.")
            return []

        chunks: list[Chunk] = []
        start = 0
        text_len = len(text)
        index = 0

        while start < text_len:
            # Determine end position for this chunk
            end = start + self._chunk_size

            if end >= text_len:
                # Last chunk — take everything remaining
                chunk_text = text[start:].strip()
                if chunk_text:
                    chunks.append(
                        Chunk(text=chunk_text, index=index, metadata=metadata)
                    )
                break

            # Try to break at a separator boundary near the end
            end = self._find_split_point(text, start, end)

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Chunk(text=chunk_text, index=index, metadata=metadata)
                )

            # Advance start, accounting for overlap
            start = end - self._chunk_overlap
            index += 1

        logger.debug(
            "Split %d characters into %d chunks (size=%d, overlap=%d)",
            text_len,
            len(chunks),
            self._chunk_size,
            self._chunk_overlap,
        )

        return chunks

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """Find the best position to split near ``end``.

        Tries each separator in ``SEPARATORS`` order, searching backward
        from ``end``. If no separator is found, falls back to splitting
        exactly at ``end``.
        """
        search_region = text[start:end]

        for sep in SEPARATORS:
            # Find the last occurrence of this separator in the region
            pos = search_region.rfind(sep)
            if pos != -1:
                split_at = start + pos + len(sep)
                # Ensure we don't create a zero-length chunk
                if split_at > start:
                    return split_at

        # Fallback: split at the original end position
        return end


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    **metadata: object,
) -> list[Chunk]:
    """Convenience function for one-off splitting without instantiating
    a ``TextSplitter``.

    Usage::

        chunks = split_text(long_text, source="resume.pdf")
    """
    splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split(text, **metadata)