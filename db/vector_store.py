"""
db/vector_store.py
==================
Read / write operations for the `documents` table.

This module is the only place that touches the `documents` table.
It provides two public functions:
  - store_chunks()  → INSERT embeddings + text + metadata into PostgreSQL
  - search()        → ANN cosine similarity search with optional metadata filters

METADATA STORED PER CHUNK:
  source       — original filename (e.g. "report.pdf")
  content      — raw text of the chunk
  embedding    — 384-dim HuggingFace vector
  file_type    — file extension (".pdf", ".txt", ".docx", ".md")
  chunk_index  — zero-based position of the chunk within the document
  total_chunks — total number of chunks produced from that document
  created_at   — auto-set by PostgreSQL to NOW() on INSERT
"""

from typing import List, Tuple, Optional
import psycopg2
from psycopg2.extras import execute_values

from db.connection import get_connection
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


def store_chunks(
    chunks: List[str],
    embeddings: List[List[float]],
    source: str = "unknown",
    file_type: str = "",
    chunk_indices: Optional[List[int]] = None,
) -> None:
    """
    Batch-insert text chunks, embeddings, and metadata into the `documents` table.

    Args:
        chunks:        List of text strings (one per chunk).
        embeddings:    Parallel list of embedding vectors (each length 384).
        source:        Original filename or identifier for traceability.
        file_type:     File extension (".pdf", ".txt", ".docx", ".md").
        chunk_indices: Zero-based index of each chunk within the document.
                       If None, defaults to [0, 1, 2, ...].
    """
    if not chunks:
        logger.warning("store_chunks called with empty chunk list — nothing to insert.")
        return

    total = len(chunks)
    if chunk_indices is None:
        chunk_indices = list(range(total))

    # Build rows: (source, content, embedding, file_type, chunk_index, total_chunks)
    rows = [
        (source, chunk, emb, file_type, idx, total)
        for chunk, emb, idx in zip(chunks, embeddings, chunk_indices)
    ]

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO documents
                        (source, content, embedding, file_type, chunk_index, total_chunks)
                    VALUES %s
                    """,
                    rows,
                    # Cast embedding list → pgvector literal e.g. '[0.1, 0.2, ...]'
                    template="(%s, %s, %s::vector, %s, %s, %s)",
                )
        logger.info(
            f"Stored {total} chunks from '{source}' "
            f"(type={file_type}) into PostgreSQL."
        )
    except psycopg2.Error as e:
        logger.error(f"Failed to store chunks: {e}")
        raise
    finally:
        conn.close()


def search(
    query_embedding: List[float],
    top_k: int = TOP_K,
    file_type: Optional[str] = None,
    source: Optional[str] = None,
) -> List[Tuple]:
    """
    Find the most semantically similar chunks using cosine similarity,
    with optional metadata pre-filters for more accurate retrieval.

    The `<=>` operator is pgvector's cosine *distance* (0 = identical, 2 = opposite).
    We ORDER BY ascending distance so the closest chunks come first.

    Args:
        query_embedding: 384-dimensional embedding of the user's question.
        top_k:           Number of results to return.
        file_type:       Optional filter — only search chunks from this file type
                         (e.g. ".pdf"). None means search all file types.
        source:          Optional filter — only search chunks from this filename.
                         None means search all sources.

    Returns:
        List of (source, content, distance, file_type, chunk_index, total_chunks)
        tuples ordered by relevance (closest first).
    """
    conn = get_connection()
    try:
        # Convert Python float list → pgvector literal: '[0.123,0.456,...]'
        # We generate these values ourselves so f-string injection is safe.
        vec_str = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"

        # ── Build optional WHERE clauses from metadata filters ─────────────
        where_clauses = []
        params = []

        if file_type:
            where_clauses.append("file_type = %s")
            params.append(file_type)
        if source:
            where_clauses.append("source = %s")
            params.append(source)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        sql = f"""
            SELECT source,
                   content,
                   embedding <=> '{vec_str}'::vector AS distance,
                   file_type,
                   chunk_index,
                   total_chunks
            FROM   documents
            {where_sql}
            ORDER  BY distance ASC
            LIMIT  {int(top_k)};
        """

        with conn.cursor() as cur:
            cur.execute(sql, params if params else None)
            results = cur.fetchall()

        logger.debug(
            f"Retrieved {len(results)} chunks for query "
            f"(top_k={top_k}, file_type={file_type}, source={source})."
        )
        return results   # [(source, content, distance, file_type, chunk_index, total_chunks), ...]

    except psycopg2.Error as e:
        logger.error(f"Vector search failed: {e}")
        raise
    finally:
        conn.close()
