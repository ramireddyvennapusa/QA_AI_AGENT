"""
db/schema.py
============
Database schema initialisation for QA_Agent.

Run this once (or on every startup) to:
  1. Enable the pgvector extension
  2. Create the `documents` table for unstructured document embeddings
  3. Create the ANN (IVFFlat) index on the embedding column

Structured data (CSV / Excel) tables are created dynamically by data_loader.py
when files are ingested — no fixed schema needed there.
"""

import psycopg2
from db.connection import get_connection
from config.settings import EMBEDDING_DIMENSION, IVFFLAT_LISTS
from utils.logger import get_logger

logger = get_logger(__name__)


def init_schema() -> None:
    """
    Initialise all required database objects.

    Safe to call multiple times: uses IF NOT EXISTS guards.
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # ── 1. Enable pgvector extension ──────────────────────────
                logger.info("Enabling pgvector extension...")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                # ── 2. Documents table ────────────────────────────────────
                # Stores text chunks from TXT / PDF / DOCX / MD files
                # alongside their 384-dimensional HuggingFace embeddings.
                logger.info("Creating 'documents' table...")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id        SERIAL PRIMARY KEY,
                        source    TEXT,           -- original filename
                        content   TEXT NOT NULL,  -- text chunk
                        embedding VECTOR({EMBEDDING_DIMENSION})  -- 384-dim HF embedding
                    );
                """)

                # ── 3. ANN index (IVFFlat, cosine distance) ───────────────
                # IVFFlat requires: lists <= number of rows in the table.
                # If lists > rows PostgreSQL returns 0 results (silent failure).
                # We dynamically pick lists = max(1, min(current_rows, configured)).
                # For a fresh/small dataset this gives lists=1 (exact scan).
                # For production (millions of rows), IVFFLAT_LISTS=100 kicks in.
                cur.execute("SELECT COUNT(*) FROM documents;")
                row_count = cur.fetchone()[0]
                effective_lists = max(1, min(row_count, IVFFLAT_LISTS))
                logger.info(
                    f"Creating IVFFlat ANN index (lists={effective_lists}, "
                    f"rows={row_count})..."
                )
                # Drop and recreate so lists value stays correct as data grows
                cur.execute("DROP INDEX IF EXISTS documents_embedding_idx;")
                cur.execute(f"""
                    CREATE INDEX documents_embedding_idx
                    ON documents
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = {effective_lists});
                """)

                logger.info("Database schema initialised successfully.")
    except psycopg2.Error as e:
        logger.error(f"Schema initialisation failed: {e}")
        raise
    finally:
        conn.close()
