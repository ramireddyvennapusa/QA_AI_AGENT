"""
db/vector_store.py
==================
Read / write operations for the `documents` table.

This module is the only place that touches the `documents` table.
It provides two public functions:
  - store_chunks()  → INSERT embeddings + text into PostgreSQL
  - search()        → ANN cosine similarity search, returns top-k chunks
"""

from typing import List, Tuple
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
) -> None:
    """
    Batch-insert text chunks and their embeddings into the `documents` table.

    Args:
        chunks:     List of text strings (one per chunk).
        embeddings: Parallel list of embedding vectors (each length 384).
        source:     Original filename or identifier for traceability.
    """
    if not chunks:
        logger.warning("store_chunks called with empty chunk list — nothing to insert.")
        return

    # Build rows as (source, content, embedding) tuples
    # pgvector accepts Python lists directly via psycopg2 adapter
    rows = [(source, chunk, embedding) for chunk, embedding in zip(chunks, embeddings)]

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO documents (source, content, embedding)
                    VALUES %s
                    """,
                    rows,
                    # Convert list → pgvector literal, e.g. '[0.1, 0.2, ...]'
                    template="(%s, %s, %s::vector)",
                )
        logger.info(f"Stored {len(chunks)} chunks from '{source}' into PostgreSQL.")
    except psycopg2.Error as e:
        logger.error(f"Failed to store chunks: {e}")
        raise
    finally:
        conn.close()


def search(
    query_embedding: List[float],
    top_k: int = TOP_K,
) -> List[Tuple[str, str, float]]:
    """
    Find the most semantically similar chunks using cosine similarity.

    The `<=>` operator is pgvector's cosine *distance* (0 = identical).
    We ORDER BY ascending distance so the closest chunks come first.

    NOTE: The vector is embedded as a string literal in the SQL query
    (not via %s binding) because psycopg2 serialises Python lists as
    PostgreSQL arrays rather than pgvector literals, which causes 0 results.

    Args:
        query_embedding: 384-dimensional embedding of the user's question.
        top_k:           Number of results to return.

    Returns:
        List of (source, content, distance) tuples ordered by relevance.
    """
    conn = get_connection()
    try:
        # Convert Python float list → pgvector literal: '[0.123,0.456,...]'
        # We generate these values ourselves so f-string injection is safe.
        vec_str = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"

        sql = f"""
            SELECT source, content,
                   embedding <=> '{vec_str}'::vector AS distance
            FROM   documents
            ORDER  BY distance ASC
            LIMIT  {int(top_k)};
        """

        with conn.cursor() as cur:
            cur.execute(sql)
            results = cur.fetchall()

        logger.debug(f"Retrieved {len(results)} chunks for query (top_k={top_k}).")
        return results  # [(source, content, distance), ...]

    except psycopg2.Error as e:
        logger.error(f"Vector search failed: {e}")
        raise
    finally:
        conn.close()


