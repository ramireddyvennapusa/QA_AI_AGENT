"""
ingestion/ingest_pipeline.py
=============================
Orchestrates the full offline ingestion workflow for QA_Agent.

DOCUMENT PIPELINE (TXT / PDF / DOCX / MD):
  file → load text + metadata → split into chunks (with index)
       → embed chunks → store in PostgreSQL with full metadata

DATA PIPELINE (CSV / Excel):
  file → load into pandas → create PostgreSQL table → insert rows

This module is called by `add_data.py` to process every file in `data/`.
"""

import os
from pathlib import Path

from ingestion.doc_loader import load_document, SUPPORTED_DOC_EXTENSIONS
from ingestion.data_loader import load_data_file, SUPPORTED_DATA_EXTENSIONS
from ingestion.splitter import split_text
from embeddings.embedding_model import embed_texts
from db.vector_store import store_chunks
from db.file_store import store_file
from utils.logger import get_logger

logger = get_logger(__name__)

# All file extensions this system can handle
ALL_SUPPORTED = SUPPORTED_DOC_EXTENSIONS | SUPPORTED_DATA_EXTENSIONS


def ingest_file(file_path: str) -> None:
    """
    Ingest a single file into QA_Agent's knowledge base.

    Routes to the correct pipeline based on file extension:
      - Documents (.txt, .md, .pdf, .docx) → vector store pipeline
      - Structured data (.csv, .xlsx, .xls) → SQL table pipeline

    Args:
        file_path: Path to the file to ingest.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in ALL_SUPPORTED:
        logger.warning(f"Skipping unsupported file: {path.name} (ext={ext})")
        return

    logger.info(f"━━━ Ingesting: {path.name} ━━━")

    if ext in SUPPORTED_DOC_EXTENSIONS:
        _ingest_document(str(path))
    elif ext in SUPPORTED_DATA_EXTENSIONS:
        _ingest_data(str(path))


def _ingest_document(file_path: str) -> None:
    """Document pipeline: store raw file → load → chunk (with index) → embed → store with metadata."""
    source = Path(file_path).name

    # Step 0: Store the original raw file bytes in PostgreSQL (raw_files table)
    store_file(file_path)

    # Step 1: Load raw text + file metadata
    text, doc_meta = load_document(file_path)
    file_type = doc_meta.get("file_type", "")

    if not text.strip():
        logger.warning(f"No text extracted from '{source}' — skipping.")
        return

    # Step 2: Split into (chunk_text, chunk_index) tuples
    chunk_tuples = split_text(text)
    if not chunk_tuples:
        logger.warning(f"No chunks created from '{source}' — skipping.")
        return

    # Unzip into parallel lists
    chunk_texts = [c for c, _ in chunk_tuples]
    chunk_indices = [i for _, i in chunk_tuples]
    total_chunks = len(chunk_texts)

    logger.info(
        f"Created {total_chunks} chunks from '{source}' "
        f"(type={file_type})"
    )

    # Step 3: Embed all chunks locally (HuggingFace, no API call)
    logger.info("Generating embeddings (local model)...")
    embeddings = embed_texts(chunk_texts)

    # Step 4: Store in PostgreSQL with full metadata
    store_chunks(
        chunks=chunk_texts,
        embeddings=embeddings,
        source=source,
        file_type=file_type,
        chunk_indices=chunk_indices,
    )
    logger.info(f"✅ Document '{source}' ingested successfully.")


def _ingest_data(file_path: str) -> None:
    """Structured data pipeline: store raw file → load → create PostgreSQL table."""
    # Step 0: Store the original raw file bytes in PostgreSQL (raw_files table)
    store_file(file_path)
    table_name = load_data_file(file_path)
    logger.info(f"✅ Data file '{Path(file_path).name}' stored in table '{table_name}'.")


def ingest_directory(directory: str = "data") -> None:
    """
    Scan a directory and ingest all supported files.

    Args:
        directory: Path to the folder containing files to ingest.
                   Defaults to the 'data/' folder in the project root.
    """
    data_dir = Path(directory)

    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir.resolve()}")
        return

    files = sorted(data_dir.iterdir())
    supported_files = [f for f in files if f.is_file() and f.suffix.lower() in ALL_SUPPORTED]

    if not supported_files:
        logger.warning(
            f"No supported files found in '{data_dir}'. "
            f"Supported types: {', '.join(sorted(ALL_SUPPORTED))}"
        )
        return

    logger.info(f"Found {len(supported_files)} file(s) to ingest in '{data_dir}'.")

    success = 0
    for file_path in supported_files:
        try:
            ingest_file(str(file_path))
            success += 1
        except Exception as e:
            logger.error(f"Failed to ingest '{file_path.name}': {e}")

    logger.info(f"Ingestion complete: {success}/{len(supported_files)} file(s) processed.")
