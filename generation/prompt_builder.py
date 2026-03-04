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

from typing import Dict, List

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


def build_sql_generation_prompt(
    query: str,
    table_schemas: Dict[str, List[Dict]]
) -> str:
    """
    Build a prompt asking Gemini to generate a SQL SELECT query.

    Args:
        query:         The user's natural language question.
        table_schemas: Dict of {table_name: [{"column_name": ..., "data_type": ...}]}

    Returns:
        SQL generation prompt string.
    """
    schema_text_parts = []
    for table, columns in table_schemas.items():
        col_info = ", ".join(
            f'{c["column_name"]} ({c["data_type"]})' for c in columns
        )
        schema_text_parts.append(f'Table "{table}": {col_info}')

    schema_text = "\n".join(schema_text_parts) or "No tables available."

    prompt = f"""You are an expert SQL query generator for PostgreSQL.

DATABASE SCHEMA:
{schema_text}

RULES:
  - Generate ONLY a SELECT statement — no INSERT, UPDATE, DELETE, DROP, etc.
  - Use proper PostgreSQL syntax
  - Use double quotes around table and column names if they contain special characters
  - Return ONLY the raw SQL query, nothing else (no markdown, no explanation)
  - If the question cannot be answered with the given schema, return: SELECT 'insufficient schema' as error

USER QUESTION:
{query}

SQL QUERY:"""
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
        # Show up to 20 rows to avoid hitting token limits
        display = results[:20]
        rows_text = "\n".join(str(row) for row in display)
        if len(results) > 20:
            rows_text += f"\n... and {len(results) - 20} more rows"
        results_text = f"Rows returned: {len(results)}\n{rows_text}"

    prompt = f"""You are a data analyst assistant. Interpret the following SQL query
results and answer the user's question in clear, natural language.

USER QUESTION:
{query}

SQL EXECUTED:
{sql}

QUERY RESULTS:
{results_text}

Provide a clear, concise answer based on the data above.

ANSWER:"""
    return prompt
