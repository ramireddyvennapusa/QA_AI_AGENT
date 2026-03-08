"""
generation/prompt_builder.py
=============================
Builds structured prompts to send to the Gemini API.

There are two prompt types:
  1. RAG prompt    — combines retrieved document chunks + the user's question
  2. SQL prompt    — gives Gemini schema info + the user's question to generate SQL
  3. Router prompt — asks Gemini to classify the query as "rag" or "data"
  4. Answer prompt — asks Gemini to synthesise a final answer from SQL results

All prompts are carefully worded to extract precise, grounded responses.
"""

from typing import Dict, List, Any

from retrieval.retriever import RetrievedChunk


def build_rag_prompt(query: str, chunks: List[RetrievedChunk]) -> str:
    """
    Build a RAG prompt using retrieved document chunks as context.

    Includes chunk metadata (file type, position) so Gemini has full
    traceability about where each piece of information came from.

    Args:
        query:  The user's question.
        chunks: List of retrieved document chunks (with metadata).

    Returns:
        A formatted prompt string ready to send to Gemini.
    """
    if not chunks:
        context_text = "No relevant documents were found in the knowledge base."
    else:
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            # Build a rich metadata header for each chunk
            meta_parts = [f"Source: {chunk.source}"]
            if chunk.file_type:
                meta_parts.append(f"Type: {chunk.file_type}")
            if chunk.total_chunks > 1:
                meta_parts.append(
                    f"Chunk: {chunk.chunk_index + 1}/{chunk.total_chunks}"
                )
            meta_parts.append(f"Relevance distance: {chunk.distance:.4f}")
            meta_header = " | ".join(meta_parts)

            context_parts.append(
                f"[Context {i} — {meta_header}]\n{chunk.content}"
            )
        context_text = "\n\n".join(context_parts)

    prompt = f"""You are a helpful AI assistant. Answer the user's question using ONLY
the provided context. If the context does not contain enough information to answer
the question, say so clearly — do not make things up.

When referencing information, you may cite the source name shown in the context headers.

═══════════════════════════ CONTEXT ════════════════════════════
{context_text}
════════════════════════════════════════════════════════════════

USER QUESTION:
{query}

ANSWER:"""
    return prompt


def build_router_prompt(query: str, available_tables: List[str]) -> str:
    """
    Build a prompt asking Gemini to classify the user's query type.

    The router must return exactly one of: "rag" or "data"

    Args:
        query:            The user's question.
        available_tables: List of structured data table names currently in the DB.

    Returns:
        A classification prompt string.
    """
    tables_info = ", ".join(available_tables) if available_tables else "none"

    prompt = f"""You are a query classifier for a hybrid AI system.

SYSTEM CAPABILITIES:
  1. "rag"  — Answer questions from unstructured documents (text, PDF, Word, Markdown)
  2. "data" — Analyse structured data from these database tables: {tables_info}

TASK:
Classify the following user query into exactly one category: "rag" or "data"

Rules:
  - Choose "data" if the query involves calculations, statistics, aggregation, 
    filtering, or analysis on tabular/spreadsheet data (sales, numbers, records, etc.)
  - Choose "rag" for everything else (concepts, explanations, definitions, document search)
  - Reply with ONLY the single word: rag   OR   data

USER QUERY:
{query}

CLASSIFICATION:"""
    return prompt


def _format_schema_block(table: str, info: Dict[str, Any]) -> str:
    """
    Format a table's schema and sample data into a clear, LLM-friendly block.

    Improvements over the old version:
      - Columns listed one-per-line with type
      - Sample rows shown as readable key=value pairs
      - Distinct values shown for low-cardinality TEXT columns (like product/region/category)
        so the model can copy exact names into WHERE clauses
    """
    columns = info.get("schema", [])
    samples = info.get("sample", [])
    distinct = info.get("distinct_values", {})

    # --- Column definitions ---
    col_lines = []
    for c in columns:
        col_lines.append(f"    - {c['column_name']} ({c['data_type']})")
    col_block = "\n".join(col_lines)

    # --- Sample rows ---
    sample_lines = []
    if samples:
        for row in samples:
            pairs = ", ".join(f"{k}={repr(v)}" for k, v in row.items())
            sample_lines.append(f"    {{ {pairs} }}")
    sample_block = (
        "  Sample rows:\n" + "\n".join(sample_lines)
        if sample_lines
        else "  (no sample rows available)"
    )

    # --- Distinct values for text columns ---
    distinct_lines = []
    for col, vals in distinct.items():
        if vals:
            quoted = ", ".join(f'"{v}"' for v in vals)
            distinct_lines.append(f"    {col}: {quoted}")
    distinct_block = (
        "  Known values (use these exact strings in WHERE/ILIKE clauses):\n"
        + "\n".join(distinct_lines)
        if distinct_lines
        else ""
    )

    parts = [
        f'Table "{table}":',
        "  Columns:",
        col_block,
        sample_block,
    ]
    if distinct_block:
        parts.append(distinct_block)

    return "\n".join(parts)


def build_sql_generation_prompt(
    query: str,
    table_schemas: Dict[str, Dict]
) -> str:
    """
    Build a prompt asking the LLM to generate a complete SQL SELECT query.

    Key improvements over v1:
      - No "SQL: SELECT" suffix trick — ask for the whole statement
      - Schema block is richer: column-per-line + sample rows + distinct values
      - More concrete examples covering aggregation, filtering, grouping
      - Explicit instruction to use the exact column/value names from the schema
      - Instruction NOT to add any prose, comments, or markdown fences

    Args:
        query:         The user's natural language question.
        table_schemas: Dict of {table_name: {"schema": [...], "sample": [...], "distinct_values": {...}}}

    Returns:
        SQL generation prompt string.
    """
    schema_blocks = []
    for table, info in table_schemas.items():
        schema_blocks.append(_format_schema_block(table, info))

    schema_text = "\n\n".join(schema_blocks) or "No tables available."

    prompt = f"""You are an expert SQL query writer for PostgreSQL.

## YOUR TASK
Write a single, complete, executable PostgreSQL SELECT statement that answers the user's question.

## RULES (follow every rule strictly)
1. Output ONLY the raw SQL query — no explanation, no markdown fences (```), no comments, no prose.
2. The query MUST start with SELECT.
3. Only SELECT is allowed — never INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE.
4. Use ILIKE '%value%' for any text/string filtering (case-insensitive matching).
5. Use exactly the column names listed in the schema below — do NOT invent columns.
6. Use exactly the table name shown in double quotes in the schema.
7. When filtering on a specific product, category, or region, use ILIKE with the known values listed.
8. For totals/sums use SUM(); for averages use AVG(); for counts use COUNT().
9. For "top N" questions add ORDER BY <metric> DESC LIMIT N.
10. For "per group" questions (by region, by category, by month) use GROUP BY.
11. To extract the month from a date column use EXTRACT(MONTH FROM <date_column>) or DATE_TRUNC('month', <date_column>).
12. End the query with a semicolon.

## DATABASE SCHEMA
{schema_text}

## EXAMPLES
Question: "how many chairs were sold in the east region?"
Answer: SELECT SUM(units_sold) AS total_units FROM sales_data WHERE product ILIKE '%chair%' AND region ILIKE '%east%';

Question: "what is the unit price of a file cabinet?"
Answer: SELECT unit_price FROM sales_data WHERE product ILIKE '%file cabinet%' LIMIT 1;

Question: "top 3 products by total revenue"
Answer: SELECT product, SUM(total_revenue) AS revenue FROM sales_data GROUP BY product ORDER BY revenue DESC LIMIT 3;

Question: "total revenue by region"
Answer: SELECT region, SUM(total_revenue) AS total_revenue FROM sales_data GROUP BY region ORDER BY total_revenue DESC;

Question: "which category had the highest average unit price?"
Answer: SELECT category, AVG(unit_price) AS avg_price FROM sales_data GROUP BY category ORDER BY avg_price DESC LIMIT 1;

Question: "total units sold per month"
Answer: SELECT DATE_TRUNC('month', sale_date) AS month, SUM(units_sold) AS total_units FROM sales_data GROUP BY month ORDER BY month;

## USER QUESTION
{query}

## SQL QUERY
"""
    return prompt


def build_sql_retry_prompt(
    query: str,
    failed_sql: str,
    error_message: str,
    table_schemas: Dict[str, Dict]
) -> str:
    """
    Build a prompt to regenerate SQL when the first attempt failed.

    Provides the error message as context so the LLM can self-correct.

    Args:
        query:         The user's original question.
        failed_sql:    The SQL that was generated and failed.
        error_message: The error returned by PostgreSQL.
        table_schemas: Current table schemas.

    Returns:
        A retry prompt string.
    """
    schema_blocks = []
    for table, info in table_schemas.items():
        schema_blocks.append(_format_schema_block(table, info))
    schema_text = "\n\n".join(schema_blocks) or "No tables available."

    prompt = f"""You are an expert PostgreSQL SQL query writer.

The SQL query below was generated for a user question but FAILED with an error.
Your task is to write a CORRECTED query that fixes the error.

## USER QUESTION
{query}

## FAILED SQL
{failed_sql}

## ERROR MESSAGE
{error_message}

## DATABASE SCHEMA
{schema_text}

## RULES
1. Output ONLY the raw SQL — no markdown, no explanation, no comments.
2. The query MUST start with SELECT and end with a semicolon.
3. Only use column names and table names as shown in the schema above.
4. Fix the exact error described above.

## CORRECTED SQL QUERY
"""
    return prompt


def build_answer_from_data_prompt(query: str, sql: str, results: List[Dict]) -> str:
    """
    Build a prompt asking Gemini to explain SQL query results in plain English.

    Args:
        query:   The original user question.
        sql:     The SQL query that was executed.
        results: List of dicts returned from the database.

    Returns:
        Answer synthesis prompt string.
    """
    if not results:
        results_text = "The query returned no results."
    else:
        # Show up to 50 rows to avoid hitting token limits while providing enough context
        display = results[:50]
        rows_text = "\n".join(str(row) for row in display)
        if len(results) > 50:
            rows_text += f"\n... and {len(results) - 50} more rows"
        results_text = f"Rows returned: {len(results)}\n{rows_text}"

    prompt = f"""You are a senior data analyst. Interpret the following SQL query
results and answer the user's question clearly, correctly, and concisely.

USER QUESTION:
{query}

SQL EXECUTED:
{sql}

QUERY RESULTS:
{results_text}

INSTRUCTIONS:
- Provide a very clear, direct answer to the user's question based strictly on the query results.
- If the query returned a single number or stat, explain what that number means in context (e.g., "The total sales for the East region is $1,250.").
- If the query returned a list, summarize it beautifully (e.g., as bullet points or a mini table).
- Do not mention the word "dict", "tuple", or "array" — format all output naturally.
- If the results are empty, state that there is no data matching the query.
- Do not guess or make up data. If data is truncated, acknowledge it if relevant.

ANSWER:"""
    return prompt
