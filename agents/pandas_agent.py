"""
agents/pandas_agent.py
=======================
Pandas Agent — performs in-memory data analysis using pandas.

This agent is a complement to the SQL Agent. It's useful for:
  - Quick analysis of a freshly loaded DataFrame (before SQL is set up)
  - Complex operations that are easier expressed in pandas than SQL
  - Exploratory data analysis (describe, value_counts, etc.)

Usage: The SQL Agent is the primary data path. The pandas agent is
available for in-memory operations if needed.
"""

import io
import pandas as pd
from pathlib import Path
from typing import Optional

from generation.prompt_builder import build_answer_from_data_prompt
from generation.generator import generate_answer
from utils.logger import get_logger

logger = get_logger(__name__)


def analyze_with_pandas(file_path: str, query: str) -> str:
    """
    Load a CSV/Excel file into pandas and answer a query about it.

    Unlike the SQL Agent (which queries PostgreSQL), this reads the file
    directly into memory. Useful for one-off analysis without full ingestion.

    Args:
        file_path: Path to the CSV or Excel file.
        query:     The user's data question.

    Returns:
        A natural-language answer derived from pandas analysis + Gemini.
    """
    path = Path(file_path)
    logger.info(f"[Pandas Agent] Loading: {path.name}")

    # ── Load file ────────────────────────────────────────────────────────
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    else:
        return f"Unsupported file type: {ext}"

    logger.info(f"[Pandas Agent] Loaded {len(df)} rows × {len(df.columns)} columns")

    # ── Generate a summary of the data ──────────────────────────────────
    # Buffer to capture pandas describe() and head() output as text
    buf = io.StringIO()
    buf.write(f"Shape: {df.shape}\n\n")
    buf.write("Columns and types:\n")
    df.dtypes.to_string(buf=buf)
    buf.write("\n\nFirst 5 rows:\n")
    df.head().to_string(buf=buf)
    buf.write("\n\nStatistical summary:\n")
    df.describe(include="all").to_string(buf=buf)
    data_summary = buf.getvalue()

    # ── Ask Gemini to answer the query based on the summary ──────────────
    # Reuse answer prompt, treating summary rows as "results"
    results = [{"data_summary": data_summary}]
    prompt = build_answer_from_data_prompt(
        query=query,
        sql="(in-memory pandas analysis)",
        results=results,
    )

    answer = generate_answer(prompt)
    logger.info("[Pandas Agent] Answer generated.")
    return answer


def get_dataframe_info(df: pd.DataFrame) -> str:
    """
    Return a text summary of a DataFrame for debugging or display.

    Args:
        df: Any pandas DataFrame.

    Returns:
        Multi-line string with shape, columns, dtypes, and head.
    """
    buf = io.StringIO()
    df.info(buf=buf)
    return buf.getvalue()
