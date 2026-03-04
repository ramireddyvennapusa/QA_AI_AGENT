"""
retrieval/retriever.py
=======================
Document retriever for the RAG engine.

Takes a plain-text query, embeds it locally, then performs an ANN
cosine similarity search in PostgreSQL to find the most relevant chunks.

Returns a list of RetrievedChunk named-tuples with full metadata for
downstream use by the RAG agent and prompt builder.

Metadata fields on each RetrievedChunk:
  source       — original filename
  content      — the raw text of the chunk
  distance     — cosine distance (lower = more similar / more relevant)
  file_type    — file extension (".pdf", ".txt", ".docx", ".md")
  chunk_index  — zero-based position of this chunk within the document
  total_chunks — total chunks from that document (for context awareness)
"""

from typing import List, NamedTuple, Optional

from embeddings.embedding_model import embed_query
from db.vector_store import search
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievedChunk(NamedTuple):
    """A single retrieved document chunk with its full metadata."""
    source:       str    # Original filename
    content:      str    # Text chunk content
    distance:     float  # Cosine distance (lower = more similar)
    file_type:    str    # File extension (".pdf", ".txt", etc.)
    chunk_index:  int    # Zero-based chunk position within the document
    total_chunks: int    # Total number of chunks from the same document


def retrieve(
    query: str,
    top_k: int = TOP_K,
    file_type: Optional[str] = None,
    source: Optional[str] = None,
) -> List[RetrievedChunk]:
    """
    Retrieve the most relevant document chunks for a query.

    Pipeline:
      1. Embed the query locally (HuggingFace, no API call)
      2. Run ANN cosine similarity search in PostgreSQL
         - Optionally pre-filter by file_type or source for accuracy
      3. Return results as RetrievedChunk objects with full metadata

    Args:
        query:     The user's natural language question.
        top_k:     Number of chunks to retrieve (default from config).
        file_type: Optional — restrict search to a specific file type
                   (e.g. ".pdf" to only search PDF documents).
        source:    Optional — restrict search to a specific filename.

    Returns:
        List of RetrievedChunk objects ordered by relevance (best first).
    """
    filter_info = ""
    if file_type:
        filter_info += f", file_type={file_type}"
    if source:
        filter_info += f", source={source}"
    logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:80]}'{filter_info}")

    # Step 1: Embed the query (local, no API)
    query_embedding = embed_query(query)

    # Step 2: ANN search in PostgreSQL (with optional metadata filters)
    raw_results = search(
        query_embedding,
        top_k=top_k,
        file_type=file_type,
        source=source,
    )

    # Step 3: Convert to typed RetrievedChunk objects
    # raw_results row: (source, content, distance, file_type, chunk_index, total_chunks)
    chunks = [
        RetrievedChunk(
            source=row[0],
            content=row[1],
            distance=row[2],
            file_type=row[3] or "",
            chunk_index=row[4] or 0,
            total_chunks=row[5] or 1,
        )
        for row in raw_results
    ]

    if chunks:
        best = chunks[0]
        logger.info(
            f"Best match: distance={best.distance:.4f} | "
            f"source='{best.source}' | "
            f"chunk {best.chunk_index + 1}/{best.total_chunks} | "
            f"type={best.file_type}"
        )
    else:
        logger.warning("No chunks retrieved — the documents table may be empty.")

    return chunks
