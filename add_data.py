# -*- coding: utf-8 -*-
"""
add_data.py
============
Offline ingestion script for QA_Agent.

RUN THIS FIRST (before main.py) to populate the knowledge base.

What it does:
  1. Validates environment configuration
  2. Initialises the PostgreSQL schema (creates tables + ANN index)
  3. Scans the data/ folder for all supported files
  4. Routes each file through the correct pipeline:
     - Documents (.txt, .md, .pdf, .docx) → embed → store in pgvector
     - Structured data (.csv, .xlsx, .xls) → load → store in PostgreSQL table

Usage:
  python add_data.py              # Process all files in data/
  python add_data.py path/to/file # Process a specific file
"""

import sys
import io

# Force UTF-8 output so box-drawing characters render correctly on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path

from config.settings import validate_config
from db.schema import init_schema
from ingestion.ingest_pipeline import ingest_directory, ingest_file
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Banner ────────────────────────────────────────────────────────────────────
BANNER = """
+----------------------------------------------------------+
|          QA_Agent -- Data Ingestion Pipeline             |
|  Documents: TXT, PDF, DOCX, MD  -> PostgreSQL pgvector  |
|  Structured: CSV, XLSX, XLS     -> PostgreSQL tables     |
+----------------------------------------------------------+
"""


def main() -> None:
    print(BANNER)

    # ── Step 1: Validate environment ─────────────────────────────────────
    logger.info("Validating environment configuration...")
    try:
        validate_config()
    except EnvironmentError as e:
        logger.error(str(e))
        sys.exit(1)

    # ── Step 2: Set up database schema ───────────────────────────────────
    logger.info("Initialising database schema...")
    try:
        init_schema()
    except Exception as e:
        logger.error(f"Database initialisation failed: {e}")
        logger.error(
            "Ensure PostgreSQL is running and pgvector is installed.\n"
            "See: https://github.com/pgvector/pgvector"
        )
        sys.exit(1)

    # ── Step 3: Ingest files ──────────────────────────────────────────────
    if len(sys.argv) > 1:
        # Specific file provided as CLI argument
        file_path = sys.argv[1]
        if not Path(file_path).exists():
            logger.error(f"File not found: {file_path}")
            sys.exit(1)
        logger.info(f"Ingesting single file: {file_path}")
        try:
            ingest_file(file_path)
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            sys.exit(1)
    else:
        # Process the entire data/ directory
        data_dir = Path("data")
        if not data_dir.exists():
            logger.warning("data/ directory not found. Creating it...")
            data_dir.mkdir()
            logger.info(
                "Place your documents (TXT, PDF, DOCX, MD) and "
                "data files (CSV, XLSX) in the data/ folder, then re-run."
            )
            return
        ingest_directory(str(data_dir))

    logger.info("✅ Ingestion complete! Run `python main.py` to start asking questions.")


if __name__ == "__main__":
    main()
