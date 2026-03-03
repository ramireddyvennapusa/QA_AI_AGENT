"""
retrieval/retriever.py
=======================
Document retriever for the RAG engine.

Takes a plain-text query, embeds it locally, then performs an ANN
cosine similarity search in PostgreSQL to find the most relevant chunks.

Returns a list of RetrievedChunk named-tuples for downstream use.
"""

from typing import List, NamedTuple

from embeddings.embedding_model import embed_query
from db.vector_store import search
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievedChunk(NamedTuple):
    """A single retrieved document chunk with its metadata."""
    source: str       # Original filename
    content: str      # Text chunk content
    distance: float   # Cosine distance (lower = more similar)


def retrieve(query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
    """
    Retrieve the most relevant document chunks for a query.

    Pipeline:
      1. Embed the query locally (HuggingFace, no API call)
      2. Run ANN cosine similarity search in PostgreSQL
      3. Return results as RetrievedChunk objects

    Args:
        query:  The user's natural language question.
        top_k:  Number of chunks to retrieve (default from config).

    Returns:
        List of RetrievedChunk objects ordered by relevance (best first).
    """
    logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:80]}...'")

    # Step 1: Embed the query (local, no API)
    query_embedding = embed_query(query)

    # Step 2: ANN search in PostgreSQL
    raw_results = search(query_embedding, top_k=top_k)

    # Step 3: Convert to typed objects
    chunks = [
        RetrievedChunk(source=src, content=content, distance=dist)
        for src, content, dist in raw_results
    ]

    if chunks:
        logger.info(f"Best match distance: {chunks[0].distance:.4f} (source: {chunks[0].source})")
    else:
        logger.warning("No chunks retrieved — the documents table may be empty.")

    return chunks
