"""
ingestion/splitter.py
=====================
Sliding-window text chunker for document ingestion.

Why chunk?
  Embedding models have a token limit (~256 tokens for all-MiniLM-L6-v2).
  Long documents must be split into smaller pieces before embedding.
  Overlap between consecutive chunks ensures that context at boundaries
  is not lost.

Algorithm:
  Slide a window of CHUNK_SIZE characters across the text,
  advancing by (CHUNK_SIZE - CHUNK_OVERLAP) each step.

Now returns (chunk_text, chunk_index) tuples so the pipeline can store
the position of each chunk as metadata in the database.
"""

from typing import List, Tuple
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from utils.logger import get_logger

logger = get_logger(__name__)


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Tuple[str, int]]:
    """
    Split a long text string into overlapping chunks with their index.

    Args:
        text:          The full document text to split.
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between consecutive chunks.

    Returns:
        List of (chunk_text, chunk_index) tuples (non-empty chunks only).
        chunk_index is zero-based position of the chunk within the document.

    Example:
        text = "ABCDEFGHIJ"  (10 chars)
        chunk_size=5, chunk_overlap=2
        → [("ABCDE", 0), ("DEFGH", 1), ("GHIJ", 2)]
    """
    if not text or not text.strip():
        logger.warning("split_text received empty text — returning empty list.")
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )

    step = chunk_size - chunk_overlap   # how far we advance each iteration
    chunks: List[Tuple[str, int]] = []
    start = 0
    index = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:                          # skip chunks that are only whitespace
            chunks.append((chunk, index))
            index += 1
        start += step

    logger.debug(
        f"split_text: {len(text)} chars → {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks
