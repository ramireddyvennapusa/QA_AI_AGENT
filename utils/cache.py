"""
utils/cache.py
==============
Query response cache for QA_Agent.

Saves Gemini API calls by caching answers to previously seen queries.
Uses a two-level cache:

  1. IN-MEMORY cache  — instant lookup during the current session (dict)
  2. ON-DISK cache    — persists across restarts (JSON file: cache/response_cache.json)

HOW IT WORKS:
  - Before calling Gemini, check if this EXACT query was answered before.
  - If found → return cached answer. Zero API calls.
  - If not found → call Gemini, store the answer, then return it.

CACHE KEY:
  The query is normalised (lowercased + stripped) before use as a key,
  so "What is RAG?" and "what is rag?" hit the same cache entry.

SAVINGS:
  - RAG path:  2 Gemini calls saved per repeated query
  - SQL path:  3 Gemini calls saved per repeated query
  - Across a session with 10 repeated questions → 20-30 calls saved
"""

import json
from pathlib import Path
from typing import Optional, List, Dict
import torch
from sentence_transformers import util

from embeddings.embedding_model import embed_query
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Cache file location ───────────────────────────────────────────────────────
_CACHE_DIR  = Path("cache")
_CACHE_FILE = _CACHE_DIR / "semantic_cache.json"

# ── In-memory cache (session-level, instant) ──────────────────────────────────
_memory_cache: List[Dict] = []

# ── Load disk cache into memory on module import ─────────────────────────────
def _load_disk_cache() -> List[Dict]:
    """Load the JSON cache from disk. Returns empty list if file missing."""
    if _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.debug(f"[Cache] Loaded {len(data)} semantic entries from disk.")
                return data
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"[Cache] Could not load cache file: {e} — starting fresh.")
    return []


def _save_disk_cache() -> None:
    """Persist the in-memory cache to disk as JSON."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_memory_cache, f, indent=2, ensure_ascii=False)
    except OSError as e:
        logger.warning(f"[Cache] Could not save cache to disk: {e}")


# Load disk cache into memory at import time
_memory_cache = _load_disk_cache()


# ── Public API ────────────────────────────────────────────────────────────────

def get_cached(query: str) -> Optional[str]:
    """
    Look up a semantically equivalent cached answer for the given query.

    Args:
        query: The user's natural language question.

    Returns:
        The cached answer string, or None if not found in cache.
    """
    if not _memory_cache:
        return None

    query_emb = embed_query(query)
    query_tensor = torch.tensor(query_emb)

    for entry in _memory_cache:
        cached_tensor = torch.tensor(entry["embedding"])
        similarity = util.cos_sim(query_tensor, cached_tensor).item()
        
        # If the cosine similarity is > 0.95, it's virtually the same question
        if similarity >= 0.95:
            logger.info(f"[Cache] Semantic HIT (sim={similarity:.3f}) for query: '{query[:60]}...' — skipping API call.")
            return entry["answer"]

    return None


def set_cached(query: str, answer: str) -> None:
    """
    Store an answer and its query embedding in the semantic cache.

    Args:
        query:  The user's natural language question.
        answer: The generated answer to cache.
    """
    if not answer or answer.startswith("[Error"):
        # Don't cache errors — the user should be able to retry
        return

    query_emb = embed_query(query)
    _memory_cache.append({
        "query": query,
        "embedding": query_emb,
        "answer": answer
    })
    _save_disk_cache()
    logger.debug(f"[Cache] Stored semantic answer for query: '{query[:60]}'")


def clear_cache() -> None:
    """
    Clear all cached responses (both in-memory and on disk).

    Useful when new documents have been ingested and answers may have changed.
    """
    global _memory_cache
    _memory_cache = []
    if _CACHE_FILE.exists():
        _CACHE_FILE.unlink()
    logger.info("[Cache] Semantic cache cleared.")


def cache_stats() -> dict:
    """
    Return basic statistics about the current cache state.

    Returns:
        Dict with 'total_entries' and 'cache_file' path.
    """
    return {
        "total_entries": len(_memory_cache),
        "cache_file":    str(_CACHE_FILE.resolve()),
        "cache_exists":  _CACHE_FILE.exists(),
    }
