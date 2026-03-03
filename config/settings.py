"""
config/settings.py
==================
Central configuration hub for QA_Agent.

Loads all environment variables from the .env file using python-dotenv.
Every other module imports from here — no hardcoded values anywhere.
"""

import os
from dotenv import load_dotenv

# Load the .env file from the project root
load_dotenv()

# ── Gemini ──────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ── PostgreSQL ───────────────────────────────────────────────
DB_NAME: str     = os.getenv("DB_NAME", "qa_agent_db")
DB_USER: str     = os.getenv("DB_USER", "postgres")
DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
DB_HOST: str     = os.getenv("DB_HOST", "localhost")
DB_PORT: int     = int(os.getenv("DB_PORT", "5432"))

# ── Embedding model (HuggingFace, runs 100% locally) ─────────
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int  = 384          # Output size of all-MiniLM-L6-v2

# ── Text chunking ────────────────────────────────────────────
CHUNK_SIZE: int    = 500   # Characters per chunk
CHUNK_OVERLAP: int = 50    # Characters shared between consecutive chunks

# ── Retrieval ────────────────────────────────────────────────
TOP_K: int = 5   # Number of similar chunks returned per query

# ── IVFFlat ANN index ────────────────────────────────────────
IVFFLAT_LISTS: int = 100   # Number of cluster centroids for the ANN index

# ── Gemini model to use ──────────────────────────────────────
GEMINI_MODEL: str = "gemini-2.0-flash"   # Free-tier friendly

# ── Validation: warn if critical values are missing ──────────
def validate_config() -> None:
    """Raise a clear error if critical env vars are not set."""
    missing = []
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        missing.append("GEMINI_API_KEY")
    if not DB_PASSWORD or DB_PASSWORD == "your_postgres_password_here":
        missing.append("DB_PASSWORD")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Please fill in your .env file."
        )
