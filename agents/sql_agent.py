"""
agents/sql_agent.py
====================
SQL Agent — converts natural language to SQL and executes it.

Pipeline:
  0. Check response cache — if query was answered before, return instantly (0 API calls)
  1. Introspect available data tables and their schemas (with distinct values)
  2. Ask the LLM to generate a SELECT query for the user's question  (1 API call)
  3. Execute the SQL safely via sql_executor (SELECT-only)
  3b. If execution fails, send the error back to the LLM for self-correction (1 retry)
  4. Ask the LLM to synthesise a plain-English answer from the results (1 API call)
  5. Cache the final answer for future reuse
  6. Return the answer

This agent is invoked when the Router classifies a query as "data".
"""

import re

from retrieval.hybrid_retriever import get_available_data_tables, get_data_table_schemas
from generation.prompt_builder import (
    build_sql_generation_prompt,
    build_sql_retry_prompt,
    build_answer_from_data_prompt,
)
from generation.generator import generate_answer, generate_sql
from db.sql_executor import run_query
from utils.cache import get_cached, set_cached
from utils.logger import get_logger

logger = get_logger(__name__)

# Maximum number of SQL generation/retry attempts before giving up
_MAX_SQL_ATTEMPTS = 2


def run_sql_agent(query: str) -> str:
    """
    Execute the SQL analysis pipeline for a data question.

    Args:
        query: The user's natural language data question.

    Returns:
        A plain-English answer derived from SQL query results,
        or a cached answer if this query was seen before.
    """
    logger.info(f"[SQL Agent] Processing: '{query[:80]}'")

    # Step 0: Check cache — return instantly if this query was answered before
    cached = get_cached(query)
    if cached:
        logger.info("[SQL Agent] Returning cached answer — 0 API calls used.")
        return cached

    # Step 1: Discover available tables and schemas (including distinct values)
    available_tables = get_available_data_tables()

    if not available_tables:
        logger.warning("[SQL Agent] No data tables found in the database.")
        return (
            "No structured data tables are available. "
            "Please ingest a CSV or Excel file first using `python add_data.py`."
        )

    # Fetch column schemas, sample rows, and distinct text values for each table
    table_schemas = get_data_table_schemas()
    logger.info(f"[SQL Agent] Found tables: {list(table_schemas.keys())}")

    # Step 2: Ask the LLM to generate the SQL query (uses SQL_LLM_PROVIDER — Gemini recommended)
    sql_prompt = build_sql_generation_prompt(query, table_schemas)
    raw_sql = generate_sql(sql_prompt)
    logger.debug(f"[SQL Agent] Raw LLM response:\n{raw_sql}")

    sql = _clean_sql(raw_sql)
    logger.info(f"[SQL Agent] Generated SQL:\n{sql}")

    # Step 3: Execute safely (SELECT only — sql_executor will reject anything else)
    # With retry: if the SQL fails, feed the error back to the LLM for correction
    results = None
    last_error = None

    for attempt in range(1, _MAX_SQL_ATTEMPTS + 1):
        try:
            _validate_select(sql)
            results = run_query(sql)
            logger.info(f"[SQL Agent] SQL executed successfully on attempt {attempt}.")
            break  # Success — exit the retry loop
        except ValueError as e:
            # Safety check triggered — SQL was not a SELECT, no point retrying
            logger.error(f"[SQL Agent] Unsafe SQL rejected: {e}")
            return f"Could not execute query safely: {e}"
        except Exception as e:
            last_error = str(e)
            logger.warning(
                f"[SQL Agent] SQL execution failed (attempt {attempt}/{_MAX_SQL_ATTEMPTS}): {e}"
            )
            if attempt < _MAX_SQL_ATTEMPTS:
                logger.info("[SQL Agent] Requesting LLM to self-correct the SQL...")
                retry_prompt = build_sql_retry_prompt(
                    query, sql, last_error, table_schemas
                )
                raw_retry = generate_sql(retry_prompt)
                logger.debug(f"[SQL Agent] Retry LLM response:\n{raw_retry}")
                sql = _clean_sql(raw_retry)
                logger.info(f"[SQL Agent] Corrected SQL:\n{sql}")

    if results is None:
        return (
            f"The SQL query could not be executed after {_MAX_SQL_ATTEMPTS} attempt(s).\n"
            f"Last error: {last_error}\n\n"
            f"Final SQL attempted:\n{sql}"
        )

    # Step 4: Ask the LLM to explain the results in plain English (1 API call)
    answer_prompt = build_answer_from_data_prompt(query, sql, results)
    answer = generate_answer(answer_prompt)

    # Step 5: Cache the final answer for future reuse (saves 2 API calls next time)
    set_cached(query, answer)

    logger.info("[SQL Agent] Answer generated and cached.")
    return answer


def _validate_select(sql: str) -> None:
    """
    Raise ValueError if the SQL does not start with SELECT (after stripping whitespace).
    This is a lightweight pre-check before the tighter safety check in sql_executor.
    """
    stripped = sql.strip().lstrip(";").strip()
    if not stripped.upper().startswith("SELECT"):
        raise ValueError(
            f"Generated SQL does not start with SELECT: {sql[:120]!r}"
        )


def _clean_sql(raw: str) -> str:
    """
    Extract the first valid SELECT statement from the LLM response.

    Small models (e.g. tinyllama) often ignore "return only SQL" instructions
    and wrap the query in explanatory prose. This function handles:
      - Bare SQL              → returned as-is
      - Markdown code fences  → ```sql\\nSELECT ...\\n```
      - Prose + embedded SQL  → "Here's a query: SELECT ...;"
      - Multiple SQL blocks   → only the FIRST valid SELECT is returned
      - Leading labels        → "SQL QUERY\\nSELECT ..." → "SELECT ..."
    """
    text = raw.strip()

    # 1. Strip markdown code fences first (```sql ... ``` or ``` ... ```)
    fence_match = re.search(r"```(?:sql)?\s*([\s\S]+?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # 2. Strip any leading label lines like "SQL:", "Answer:", "SQL QUERY", etc.
    #    until we hit a line that starts with SELECT
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("SELECT"):
            text = "\n".join(lines[i:]).strip()
            break

    # 3. Extract a valid SELECT ... FROM ... statement.
    sql_match = re.search(
        r"(SELECT\b(?:(?!SELECT\b)[\s\S])*?\bFROM\b[\s\S]*?)(;|$)",
        text,
        re.IGNORECASE,
    )
    if sql_match:
        candidate = sql_match.group(1).strip()
        if sql_match.group(2) == ";":
            candidate += ";"
        return candidate

    # 4. Fallback for simple SELECT without FROM (e.g. SELECT 1)
    alt_match = re.search(
        r"(SELECT\b(?:(?!SELECT\b)[\s\S])*?)(;|$)",
        text,
        re.IGNORECASE,
    )
    if alt_match:
        candidate = alt_match.group(1).strip()
        if alt_match.group(2) == ";":
            candidate += ";"
        return candidate

    # 5. Last resort — return whatever we have and let the executor surface the error
    return text
