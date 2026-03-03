"""
agents/sql_agent.py
====================
SQL Agent — converts natural language to SQL and executes it.

Pipeline:
  1. Introspect available data tables and their schemas
  2. Ask Gemini to generate a SELECT query for the user's question
  3. Execute the SQL safely via sql_executor (SELECT-only)
  4. Ask Gemini to synthesise a plain-English answer from the results

This agent is invoked when the Router classifies a query as "data".
"""

from retrieval.hybrid_retriever import get_available_data_tables, get_data_table_schemas
from generation.prompt_builder import build_sql_generation_prompt, build_answer_from_data_prompt
from generation.generator import generate_answer
from db.sql_executor import run_query
from utils.logger import get_logger

logger = get_logger(__name__)


def run_sql_agent(query: str) -> str:
    """
    Execute the SQL analysis pipeline for a data question.

    Args:
        query: The user's natural language data question.

    Returns:
        A plain-English answer derived from SQL query results.
    """
    logger.info(f"[SQL Agent] Processing: '{query[:80]}'")

    # Step 1: Discover available tables and schemas
    available_tables = get_available_data_tables()

    if not available_tables:
        logger.warning("[SQL Agent] No data tables found in the database.")
        return (
            "No structured data tables are available. "
            "Please ingest a CSV or Excel file first using `python add_data.py`."
        )

    # Fetch column schemas for each table
    table_schemas = get_data_table_schemas()
    logger.info(f"[SQL Agent] Found tables: {list(table_schemas.keys())}")

    # Step 2: Ask Gemini to generate the SQL query
    sql_prompt = build_sql_generation_prompt(query, table_schemas)
    raw_sql = generate_answer(sql_prompt)

    # Clean up the SQL (remove markdown code fences if Gemini adds them)
    sql = _clean_sql(raw_sql)
    logger.info(f"[SQL Agent] Generated SQL:\n{sql}")

    # Step 3: Execute safely (SELECT only — sql_executor will reject anything else)
    try:
        results = run_query(sql)
    except ValueError as e:
        # Safety check triggered — SQL was not a SELECT
        logger.error(f"[SQL Agent] Unsafe SQL rejected: {e}")
        return f"Could not execute query safely: {e}"
    except Exception as e:
        logger.error(f"[SQL Agent] SQL execution failed: {e}")
        return f"The generated SQL failed to execute: {e}\n\nGenerated SQL was:\n{sql}"

    # Step 4: Ask Gemini to explain the results in plain English
    answer_prompt = build_answer_from_data_prompt(query, sql, results)
    answer = generate_answer(answer_prompt)

    logger.info("[SQL Agent] Answer generated from data.")
    return answer


def _clean_sql(raw: str) -> str:
    """
    Remove markdown code fences that Gemini sometimes wraps SQL in.

    Examples handled:
      ```sql\nSELECT ...\n```  →  SELECT ...
      ```\nSELECT ...\n```     →  SELECT ...
    """
    lines = raw.strip().splitlines()
    # Strip opening and closing code fence lines
    cleaned = [
        line for line in lines
        if not line.strip().startswith("```")
    ]
    return "\n".join(cleaned).strip()
