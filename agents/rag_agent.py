"""
agents/rag_agent.py
====================
RAG Agent — handles document-based question answering.

Pipeline:
  1. Retrieve the most relevant document chunks via ANN similarity search
  2. Build a RAG prompt (question + retrieved context)
  3. Send to Gemini for grounded answer generation
  4. Return the answer

This agent is invoked when the Router classifies a query as "rag".
"""

from typing import List

from retrieval.retriever import retrieve, RetrievedChunk
from generation.prompt_builder import build_rag_prompt
from generation.generator import generate_answer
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
        A grounded answer string from Gemini, or an error message.
    """
    logger.info(f"[RAG Agent] Processing: '{query[:80]}'")

    # Step 1: Semantic retrieval from PostgreSQL
    chunks: List[RetrievedChunk] = retrieve(query, top_k=top_k)

    if not chunks:
        logger.warning("[RAG Agent] No relevant chunks found.")
        return (
            "I couldn't find relevant information in the knowledge base to answer "
            "your question. Please make sure documents have been ingested using "
            "`python add_data.py`."
        )

    # Step 2: Build grounded prompt
    prompt = build_rag_prompt(query, chunks)

    # Step 3: Generate answer via Gemini
    logger.info(f"[RAG Agent] Sending {len(chunks)} chunks to Gemini for answer generation.")
    answer = generate_answer(prompt)

    logger.info("[RAG Agent] Answer generated.")
    return answer
