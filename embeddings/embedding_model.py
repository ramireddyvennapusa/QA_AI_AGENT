"""
embeddings/embedding_model.py
==============================
Local embedding model using HuggingFace sentence-transformers.

MODEL: sentence-transformers/all-MiniLM-L6-v2
  - Produces 384-dimensional dense vectors
  - Runs 100% locally (no API key, no network required after first download)
  - First run downloads ~90 MB model to ~/.cache/huggingface/

DESIGN: Singleton pattern
  The SentenceTransformer model is expensive to load (few seconds).
  We load it once and reuse the same instance for all calls.
"""

from typing import List
from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL_NAME
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Singleton instance ────────────────────────────────────────────────────────
# _model is None until first call to get_model() / embed()
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """
    Load the embedding model on first call; return cached instance thereafter.

    Returns:
        A loaded SentenceTransformer model.
    """
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        logger.info("(First run downloads ~90 MB — cached after that)")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded successfully.")
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of text strings into 384-dimensional vectors.

    Args:
        texts: List of strings to embed (chunks or queries).

    Returns:
        List of float lists, one per input text.
        Shape: (len(texts), 384)
    """
    model = get_model()
    logger.debug(f"Embedding {len(texts)} text(s)...")
    # encode() returns a numpy array; convert to plain Python lists for psycopg2
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """
    Convenience wrapper to embed a single query string.

    Args:
        query: The user's question or search string.

    Returns:
        A single 384-dimensional embedding vector (list of floats).
    """
    return embed_texts([query])[0]
