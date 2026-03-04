"""
db/schema.py
============
Database schema initialisation for QA_Agent.

Run this once (or on every startup) to:
  1. Enable the pgvector extension
  2. Create the `documents` table for unstructured document embeddings
     (now includes rich metadata columns for filtered/accurate retrieval)
  3. Create the ANN (IVFFlat) index on the embedding column

Structured data (CSV / Excel) tables are created dynamically by data_loader.py
when files are ingested — no fixed schema needed there.

METADATA COLUMNS (added for accurate retrieval):
  file_type    — extension of the source file (.txt, .pdf, .docx, .md)
  chunk_index  — zero-based position of this chunk in the document
  total_chunks — total number of chunks produced from that document
  created_at   — UTC timestamp when this chunk was ingested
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
    Also adds new metadata columns to existing tables via ALTER TABLE IF NOT EXISTS.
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
                # alongside their 384-dimensional HuggingFace embeddings and metadata.
                logger.info("Creating 'documents' table...")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id           SERIAL PRIMARY KEY,
                        source       TEXT,                    -- original filename
                        content      TEXT NOT NULL,           -- raw text chunk
                        embedding    VECTOR({EMBEDDING_DIMENSION}),  -- 384-dim HF embedding
                        file_type    TEXT,                    -- file extension (.pdf, .txt, etc.)
                        chunk_index  INTEGER DEFAULT 0,       -- position of chunk in document
                        total_chunks INTEGER DEFAULT 1,       -- total chunks from that document
                        created_at   TIMESTAMPTZ DEFAULT NOW() -- ingestion timestamp (UTC)
                    );
                """)

                # ── 2b. Add metadata columns to existing table (upgrade path) ─
                # Safe to run on an old table that was created before the metadata
                # columns were introduced — IF NOT EXISTS prevents errors.
                for col_def in [
                    ("file_type",    "TEXT"),
                    ("chunk_index",  "INTEGER DEFAULT 0"),
                    ("total_chunks", "INTEGER DEFAULT 1"),
                    ("created_at",   "TIMESTAMPTZ DEFAULT NOW()"),
                ]:
                    col_name, col_type = col_def
                    cur.execute(f"""
                        ALTER TABLE documents
                        ADD COLUMN IF NOT EXISTS {col_name} {col_type};
                    """)

                # ── 3. ANN index (IVFFlat, cosine distance) ───────────────
                cur.execute("SELECT COUNT(*) FROM documents;")
                row_count = cur.fetchone()[0]
                effective_lists = max(1, min(row_count, IVFFLAT_LISTS))
                logger.info(
                    f"Creating IVFFlat ANN index (lists={effective_lists}, "
                    f"rows={row_count})..."
                )
                cur.execute("DROP INDEX IF EXISTS documents_embedding_idx;")
                cur.execute(f"""
                    CREATE INDEX documents_embedding_idx
                    ON documents
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = {effective_lists});
                """)

                # ── 4. Index on metadata columns for fast filtering ───────
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS documents_source_idx
                    ON documents (source);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS documents_file_type_idx
                    ON documents (file_type);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS documents_created_at_idx
                    ON documents (created_at);
                """)

                # ── 5. Raw files table ────────────────────────────────────
                # Stores the original file bytes (BYTEA) so the system is
                # fully self-contained — no need to keep the data/ folder.
                logger.info("Creating 'raw_files' table...")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS raw_files (
                        id          SERIAL PRIMARY KEY,
                        filename    TEXT NOT NULL UNIQUE,   -- original filename
                        file_type   TEXT,                   -- extension (.pdf, .txt, etc.)
                        file_data   BYTEA NOT NULL,         -- raw binary content of the file
                        file_size   INTEGER,                -- size in bytes
                        ingested_at TIMESTAMPTZ DEFAULT NOW()  -- UTC ingestion timestamp
                    );
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS raw_files_filename_idx
                    ON raw_files (filename);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS raw_files_file_type_idx
                    ON raw_files (file_type);
                """)

                logger.info("Database schema initialised successfully.")
    except psycopg2.Error as e:
        logger.error(f"Schema initialisation failed: {e}")
        raise
    finally:
        conn.close()
