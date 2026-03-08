"""
retrieval/hybrid_retriever.py
==============================
Hybrid retriever that coordinates both retrieval paths.

The system stores two types of knowledge:
  1. Unstructured documents → PostgreSQL `documents` table (pgvector)
  2. Structured data        → PostgreSQL user tables (CSV/Excel)

This module provides a unified interface that the LangGraph workflow
can call to understand what data is available in each path.
"""

from typing import Dict, List

from db.sql_executor import list_tables, get_table_schema, get_table_sample
from retrieval.retriever import retrieve, RetrievedChunk
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)

# Maximum number of distinct values to fetch per low-cardinality text column
_MAX_DISTINCT = 20
# Threshold: only fetch distinct values for columns with <= this many unique values
_DISTINCT_THRESHOLD = 30


def get_available_data_tables() -> List[str]:
    """
    Return all PostgreSQL tables that contain structured (CSV/Excel) data.

    Filters out system tables (documents, information_schema, etc.).
    These are the tables the SQL Agent can query.
    """
    all_tables = list_tables()
    # Exclude the documents table (that's for vector search, not SQL analytics)
    data_tables = [t for t in all_tables if t != "documents"]
    logger.debug(f"Available data tables: {data_tables}")
    return data_tables


def get_distinct_values(table_name: str, schema: List[Dict]) -> Dict[str, List]:
    """
    For low-cardinality text/varchar columns, fetch the distinct values.

    This helps the SQL generator use exact string values in WHERE/ILIKE clauses
    instead of guessing, which dramatically reduces "no rows returned" errors.

    Args:
        table_name: Name of the table.
        schema:     Column schema list from get_table_schema().

    Returns:
        Dict mapping column_name -> list of distinct values (strings).
    """
    from db.sql_executor import run_query
    import re

    distinct = {}
    text_types = {"text", "character varying", "varchar", "char", "character"}

    for col in schema:
        col_name = col["column_name"]
        data_type = col.get("data_type", "").lower()

        # Only probe text/varchar columns
        if data_type not in text_types:
            continue

        # Safety: column names must be simple identifiers
        if not re.match(r"^[a-zA-Z0-9_]+$", col_name):
            continue
        if not re.match(r"^[a-zA-Z0-9_]+$", table_name):
            continue

        try:
            # First get the count of distinct values to avoid fetching huge lists
            count_sql = f'SELECT COUNT(DISTINCT "{col_name}") FROM "{table_name}";'
            count_result = run_query(count_sql)
            if not count_result:
                continue
            count_val = list(count_result[0].values())[0]
            if count_val is None or int(count_val) > _DISTINCT_THRESHOLD:
                continue  # Skip high-cardinality columns

            # Fetch the actual distinct values
            vals_sql = (
                f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                f'WHERE "{col_name}" IS NOT NULL '
                f'ORDER BY "{col_name}" LIMIT {_MAX_DISTINCT};'
            )
            val_rows = run_query(vals_sql)
            vals = [str(list(r.values())[0]) for r in val_rows if list(r.values())[0] is not None]
            if vals:
                distinct[col_name] = vals
        except Exception as e:
            logger.debug(f"Could not fetch distinct values for {table_name}.{col_name}: {e}")

    return distinct


def get_data_table_schemas() -> Dict[str, Dict]:
    """
    Return a dict mapping each data table name to its column schema,
    sample data, and distinct text values.

    Used by the SQL Agent to build accurate queries.
    """
    tables = get_available_data_tables()
    schemas = {}
    for table in tables:
        try:
            col_schema = get_table_schema(table)
            sample_rows = get_table_sample(table, limit=3)
            distinct_vals = get_distinct_values(table, col_schema)
            schemas[table] = {
                "schema": col_schema,
                "sample": sample_rows,
                "distinct_values": distinct_vals,
            }
        except Exception as e:
            logger.warning(f"Could not retrieve schema for table '{table}': {e}")
    return schemas


def retrieve_document_context(query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
    """
    Wrapper around the document retriever for use within the hybrid system.

    Args:
        query:  User's question.
        top_k:  Number of chunks to retrieve.

    Returns:
        List of RetrievedChunk objects.
    """
    return retrieve(query, top_k=top_k)
