"""
generation/generator.py
========================
Gemini API wrapper for QA_Agent.

Gemini is the ONLY external API call in the entire system.
It is used for:
  1. Query routing (classify as "rag" or "data")
  2. SQL generation (natural language → SQL)
  3. Answer generation (context/data → final answer)

All other operations (embeddings, chunking, SQL execution) run locally.
"""

import google.generativeai as genai

from config.settings import GEMINI_API_KEY, GEMINI_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Configure the Gemini SDK once at import time ──────────────────────────────
genai.configure(api_key=GEMINI_API_KEY)


def _get_model() -> genai.GenerativeModel:
    """Return a configured Gemini GenerativeModel instance."""
    return genai.GenerativeModel(model_name=GEMINI_MODEL)


def generate_answer(prompt: str) -> str:
    """
    Send a prompt to Gemini and return the response text.

    This is the single function that all agents use to call Gemini.
    Handles errors gracefully so the CLI doesn't crash on API issues.

    Args:
        prompt: A fully formatted prompt string.

    Returns:
        The Gemini response text, or an error message string.
    """
    logger.debug(f"Sending prompt to Gemini ({GEMINI_MODEL}): {len(prompt)} chars")
    try:
        model = _get_model()
        response = model.generate_content(prompt)
        answer = response.text.strip()
        logger.debug(f"Gemini response received: {len(answer)} chars")
        return answer
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        # Return a graceful error message rather than crashing
        return f"[Error contacting Gemini API: {e}]"
