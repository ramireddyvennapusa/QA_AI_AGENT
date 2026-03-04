"""
agents/rag_agent.py
====================
RAG Agent — handles document-based question answering.

Pipeline:
  0. Check response cache — if query was answered before, return instantly (0 API calls)
  1. Retrieve the most relevant document chunks via ANN similarity search
  2. Build a RAG prompt (question + retrieved context with metadata)
  3. Send to Gemini for grounded answer generation
  4. Store the answer in cache for future reuse
  5. Return the answer

This agent is invoked when the Router classifies a query as "rag".
"""

from typing import List

from retrieval.retriever import retrieve, RetrievedChunk
from generation.prompt_builder import build_rag_prompt
from generation.generator import generate_answer
from utils.cache import get_cached, set_cached
from config.settings import TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


def run_rag_agent(query: str, top_k: int = TOP_K) -> str:
    """
    Execute the full RAG pipeline for a document question.

    Args:
        query:  The user's natural language question.
        top_k:  Number of document chunks to retrieve for context.

    Returns:
        A grounded answer string from Gemini, or a cached answer,
        or an error message if retrieval fails.
    """
    logger.info(f"[RAG Agent] Processing: '{query[:80]}'")

    # Step 0: Check cache — return instantly if this query was answered before
    cached = get_cached(query)
    if cached:
        logger.info("[RAG Agent] Returning cached answer — 0 API calls used.")
        return cached

    # Step 1: Semantic retrieval from PostgreSQL
    chunks: List[RetrievedChunk] = retrieve(query, top_k=top_k)

    if not chunks:
        logger.warning("[RAG Agent] No relevant chunks found.")
        return (
            "I couldn't find relevant information in the knowledge base to answer "
            "your question. Please make sure documents have been ingested using "
            "`python add_data.py`."
        )

    # Step 2: Build grounded prompt with metadata-rich context headers
    prompt = build_rag_prompt(query, chunks)

    # Step 3: Generate answer via Gemini (1 API call)
    logger.info(f"[RAG Agent] Sending {len(chunks)} chunks to Gemini for answer generation.")
    answer = generate_answer(prompt)

    # Step 4: Cache the answer for future reuse (saves API calls on repeat queries)
    set_cached(query, answer)

    logger.info("[RAG Agent] Answer generated and cached.")
    return answer
