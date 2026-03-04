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
import hashlib
from pathlib import Path
from typing import Optional
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Cache file location ───────────────────────────────────────────────────────
_CACHE_DIR  = Path("cache")
_CACHE_FILE = _CACHE_DIR / "response_cache.json"

# ── In-memory cache (session-level, instant) ──────────────────────────────────
_memory_cache: dict = {}

# ── Load disk cache into memory on module import ─────────────────────────────
def _load_disk_cache() -> dict:
    """Load the JSON cache from disk. Returns empty dict if file missing."""
    if _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.debug(f"[Cache] Loaded {len(data)} entries from disk.")
                return data
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"[Cache] Could not load cache file: {e} — starting fresh.")
    return {}


def _save_disk_cache() -> None:
    """Persist the in-memory cache to disk as JSON."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_memory_cache, f, indent=2, ensure_ascii=False)
    except OSError as e:
        logger.warning(f"[Cache] Could not save cache to disk: {e}")


def _make_key(query: str) -> str:
    """
    Create a stable, normalised cache key from a query string.

    Lowercases and strips whitespace so minor variations map to the same key.
    Uses an MD5 hash to keep keys short and filesystem-safe.
    """
    normalised = query.strip().lower()
    return hashlib.md5(normalised.encode("utf-8")).hexdigest()


# Load disk cache into memory at import time
_memory_cache = _load_disk_cache()


# ── Public API ────────────────────────────────────────────────────────────────

def get_cached(query: str) -> Optional[str]:
    """
    Look up a cached answer for the given query.

    Args:
        query: The user's natural language question.

    Returns:
        The cached answer string, or None if not found in cache.
    """
    key = _make_key(query)
    answer = _memory_cache.get(key)
    if answer:
        logger.info(f"[Cache] HIT for query: '{query[:60]}...' — skipping Gemini API call.")
    return answer


def set_cached(query: str, answer: str) -> None:
    """
    Store an answer in the cache (both in memory and on disk).

    Args:
        query:  The user's natural language question.
        answer: The Gemini-generated answer to cache.
    """
    if not answer or answer.startswith("[Error"):
        # Don't cache errors — the user should be able to retry
        return

    key = _make_key(query)
    _memory_cache[key] = answer
    _save_disk_cache()
    logger.debug(f"[Cache] Stored answer for query: '{query[:60]}'")


def clear_cache() -> None:
    """
    Clear all cached responses (both in-memory and on disk).

    Useful when new documents have been ingested and answers may have changed.
    """
    global _memory_cache
    _memory_cache = {}
    if _CACHE_FILE.exists():
        _CACHE_FILE.unlink()
    logger.info("[Cache] Cache cleared.")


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
