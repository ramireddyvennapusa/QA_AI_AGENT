"""
db/file_store.py
================
Raw file storage for QA_Agent.

Stores the ORIGINAL file binary (BYTEA) in PostgreSQL alongside its metadata.
This lets you retrieve, inspect, or restore any ingested file directly from
the database — no need to keep the data/ folder as a permanent dependency.

TABLE: raw_files
  id          — auto-incremented primary key
  filename    — original filename (e.g. "report.pdf")
  file_type   — extension (".pdf", ".txt", ".docx", ".md", ".csv", ".xlsx")
  file_data   — the full file bytes (BYTEA — PostgreSQL binary large object)
  file_size   — size in bytes (for quick inspection without reading file_data)
  ingested_at — UTC timestamp of when the file was stored

PUBLIC API:
  store_file(file_path)            → INSERT raw file into raw_files
  file_exists(filename)            → bool (skip re-ingesting same file)
  get_file(filename) -> bytes      → retrieve raw file bytes by name
  list_files()       -> List[dict] → list all stored files with metadata
"""

from pathlib import Path
from typing import List, Dict, Optional
import psycopg2

from db.connection import get_connection
from utils.logger import get_logger

logger = get_logger(__name__)


def store_file(file_path: str) -> bool:
    """
    Read a file from disk and store its raw bytes in the raw_files table.

    Skips the file silently if a file with the same filename already exists
    in the table (idempotent — safe to call on re-ingestion).

    Args:
        file_path: Absolute or relative path to the file on disk.

    Returns:
        True  — file was stored successfully.
        False — file was skipped (already exists in DB).
    """
    path = Path(file_path)
    filename = path.name
    file_type = path.suffix.lower()

    # ── Skip if already stored ────────────────────────────────────────────────
    if file_exists(filename):
        logger.info(f"[FileStore] '{filename}' already in raw_files — skipping.")
        return False

    # ── Read raw bytes from disk ──────────────────────────────────────────────
    file_bytes = path.read_bytes()
    file_size  = len(file_bytes)

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO raw_files (filename, file_type, file_data, file_size)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (filename, file_type, psycopg2.Binary(file_bytes), file_size),
                )
        logger.info(
            f"[FileStore] Stored '{filename}' "
            f"({file_size:,} bytes, type={file_type})."
        )
        return True
    except psycopg2.Error as e:
        logger.error(f"[FileStore] Failed to store '{filename}': {e}")
        raise
    finally:
        conn.close()


def file_exists(filename: str) -> bool:
    """
    Check whether a file with the given filename is already in raw_files.

    Args:
        filename: The filename to check (e.g. "report.pdf").

    Returns:
        True if at least one row with that filename exists, False otherwise.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM raw_files WHERE filename = %s LIMIT 1;",
                (filename,),
            )
            return cur.fetchone() is not None
    finally:
        conn.close()


def get_file(filename: str) -> Optional[bytes]:
    """
    Retrieve the raw bytes of a stored file by its filename.

    Args:
        filename: The filename to retrieve (e.g. "report.pdf").

    Returns:
        The raw file bytes, or None if the file is not found.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_data FROM raw_files WHERE filename = %s LIMIT 1;",
                (filename,),
            )
            row = cur.fetchone()
            if row:
                # psycopg2 returns memoryview for BYTEA — convert to bytes
                return bytes(row[0])
            return None
    finally:
        conn.close()


def list_files() -> List[Dict]:
    """
    Return a list of all files stored in raw_files with their metadata.

    Does NOT return file_data (the binary content) to keep the response light.

    Returns:
        List of dicts: [{"filename": ..., "file_type": ...,
                          "file_size": ..., "ingested_at": ...}, ...]
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT filename, file_type, file_size, ingested_at
                FROM   raw_files
                ORDER  BY ingested_at DESC;
                """
            )
            rows = cur.fetchall()
        return [
            {
                "filename":    row[0],
                "file_type":   row[1],
                "file_size":   row[2],
                "ingested_at": row[3],
            }
            for row in rows
        ]
    finally:
        conn.close()
