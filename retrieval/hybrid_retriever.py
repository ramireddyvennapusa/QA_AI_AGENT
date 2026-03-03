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

from db.sql_executor import list_tables, get_table_schema
from retrieval.retriever import retrieve, RetrievedChunk
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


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


def get_data_table_schemas() -> Dict[str, List[Dict]]:
    """
    Return a dict mapping each data table name to its column schema.

    Used by the SQL Agent to build accurate queries:
      {"sales": [{"column_name": "amount", "data_type": "double precision"}, ...], ...}
    """
    tables = get_available_data_tables()
    schemas = {}
    for table in tables:
        try:
            schemas[table] = get_table_schema(table)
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
