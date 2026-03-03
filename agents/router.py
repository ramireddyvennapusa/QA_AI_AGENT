"""
agents/router.py
================
Intelligent query router for QA_Agent.

Given a user query, this agent asks Gemini to classify it as:
  - "rag"  → route to the RAG Agent (document QA)
  - "data" → route to the SQL/Pandas Agent (data analysis)

The classification is context-aware: it tells Gemini what structured
data tables are currently available so it can make an informed decision.
"""

from retrieval.hybrid_retriever import get_available_data_tables
from generation.prompt_builder import build_router_prompt
from generation.generator import generate_answer
from utils.logger import get_logger

logger = get_logger(__name__)

# Valid route labels
ROUTE_RAG  = "rag"
ROUTE_DATA = "data"


def route_query(query: str) -> str:
    """
    Classify a user query and return the appropriate route.

    Args:
        query: The user's natural language question.

    Returns:
        "rag" or "data" (always lowercase, always one of these two).
    """
    # Discover what structured tables exist right now
    available_tables = get_available_data_tables()

    # If there are no data tables, always use RAG
    if not available_tables:
        logger.info("No data tables found — defaulting to RAG route.")
        return ROUTE_RAG

    # Build the classification prompt and ask Gemini
    prompt = build_router_prompt(query, available_tables)
    raw_response = generate_answer(prompt)

    # Parse response — clean up and extract the keyword
    route = raw_response.strip().lower().split()[0] if raw_response.strip() else ROUTE_RAG

    # Validate — default to "rag" if Gemini returns something unexpected
    if route not in (ROUTE_RAG, ROUTE_DATA):
        logger.warning(
            f"Router returned unexpected classification '{raw_response}' — "
            f"defaulting to '{ROUTE_RAG}'."
        )
        route = ROUTE_RAG

    logger.info(f"Query routed to: [{route.upper()}]")
    return route
