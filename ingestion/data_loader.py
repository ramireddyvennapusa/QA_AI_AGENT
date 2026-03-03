"""
ingestion/data_loader.py
=========================
Structured data loader for CSV and Excel files.

When a CSV or Excel file is ingested, this module:
  1. Reads the file into a pandas DataFrame
  2. Creates (or replaces) a corresponding PostgreSQL table
  3. Inserts all rows from the DataFrame into the table

The table name is derived from the filename (e.g., sales_data.csv → sales_data).

This allows the SQL Agent to run SQL queries (SUM, AVG, GROUP BY, etc.)
directly against structured data stored in PostgreSQL.
"""

import re
import pandas as pd
import psycopg2
from pathlib import Path
from typing import Optional

from db.connection import get_connection
from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_DATA_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def _safe_table_name(filename: str) -> str:
    """
    Convert a filename to a safe PostgreSQL table name.

    Rules:
      - Strip extension
      - Replace spaces and hyphens with underscores
      - Remove all non-alphanumeric/underscore characters
      - Lowercase everything
      - Must not start with a digit (prefix 'tbl_' if it does)

    Example: "Sales Data 2024.csv" → "sales_data_2024"
    """
    stem = Path(filename).stem                        # without extension
    name = re.sub(r"[\s\-]+", "_", stem)              # spaces/dashes → _
    name = re.sub(r"[^a-zA-Z0-9_]", "", name)        # strip special chars
    name = name.lower()
    if name and name[0].isdigit():
        name = "tbl_" + name
    if not name:
        name = "imported_data"
    return name


def _pandas_dtype_to_pg(dtype) -> str:
    """
    Map a pandas dtype to a PostgreSQL column type.

    This is a best-effort mapping; TEXT is the safe fallback.
    """
    dtype_str = str(dtype)
    if "int" in dtype_str:
        return "BIGINT"
    elif "float" in dtype_str:
        return "DOUBLE PRECISION"
    elif "bool" in dtype_str:
        return "BOOLEAN"
    elif "datetime" in dtype_str:
        return "TIMESTAMP"
    else:
        return "TEXT"


def load_data_file(file_path: str, table_name: Optional[str] = None) -> str:
    """
    Load a CSV or Excel file into a PostgreSQL table.

    Args:
        file_path:  Path to the .csv, .xlsx, or .xls file.
        table_name: Override the auto-generated table name (optional).

    Returns:
        The PostgreSQL table name where data was stored.

    Raises:
        ValueError:      If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_DATA_EXTENSIONS:
        raise ValueError(
            f"Unsupported data format: '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_DATA_EXTENSIONS)}"
        )

    # ── 1. Read into DataFrame ────────────────────────────────────────────
    logger.info(f"Reading data file: {path.name}")
    if ext == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    # Clean column names: lowercase, underscores
    df.columns = [
        re.sub(r"[^a-z0-9_]", "", col.lower().replace(" ", "_"))
        for col in df.columns
    ]

    logger.info(f"Loaded {len(df)} rows × {len(df.columns)} columns")

    # ── 2. Determine table name ───────────────────────────────────────────
    tbl = table_name or _safe_table_name(path.name)
    logger.info(f"Target PostgreSQL table: '{tbl}'")

    # ── 3. Create table and insert data ──────────────────────────────────
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # Build CREATE TABLE SQL from DataFrame dtypes
                col_defs = ",\n    ".join(
                    f'"{col}" {_pandas_dtype_to_pg(df[col].dtype)}'
                    for col in df.columns
                )
                create_sql = f"""
                    DROP TABLE IF EXISTS "{tbl}";
                    CREATE TABLE "{tbl}" (
                        id SERIAL PRIMARY KEY,
                        {col_defs}
                    );
                """
                cur.execute(create_sql)
                logger.debug(f"Table '{tbl}' created.")

                # Insert rows in batches of 500 for efficiency
                BATCH = 500
                rows = [tuple(row) for row in df.itertuples(index=False)]
                col_names = ", ".join(f'"{c}"' for c in df.columns)
                placeholders = ", ".join(["%s"] * len(df.columns))
                insert_sql = f'INSERT INTO "{tbl}" ({col_names}) VALUES ({placeholders})'

                for i in range(0, len(rows), BATCH):
                    cur.executemany(insert_sql, rows[i : i + BATCH])
                    logger.debug(f"Inserted batch {i // BATCH + 1} ({min(i + BATCH, len(rows))} rows so far)")

        logger.info(f"Stored {len(df)} rows into table '{tbl}'.")
    except psycopg2.Error as e:
        logger.error(f"Failed to store data in PostgreSQL: {e}")
        raise
    finally:
        conn.close()

    return tbl
