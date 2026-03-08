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

# ── LLM Provider ─────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").lower() # Default to gemini, convert to lowercase for consistency

# ── SQL-specific LLM Provider ────────────────────────────────
# If set, the SQL agent uses this provider (e.g. 'gemini') for SQL generation
# regardless of the global LLM_PROVIDER. This ensures reliable SQL even when
# using a small local model (tinyllama etc.) for general chat.
# Defaults to 'gemini' if GEMINI_API_KEY is present, else falls back to LLM_PROVIDER.
_sql_provider_env: str = os.getenv("SQL_LLM_PROVIDER", "").lower()
SQL_LLM_PROVIDER: str = _sql_provider_env if _sql_provider_env else LLM_PROVIDER

# ── Gemini ──────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash") # Free-tier friendly

# ── XAI ─────────────────────────────────────────────────────
XAI_API_KEY: str = os.getenv("XAI_API_KEY", "")
XAI_MODEL: str = os.getenv("XAI_MODEL", "grok-2-latest")

# ── Ollama ───────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str    = os.getenv("OLLAMA_MODEL", "llama3")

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
CHUNK_SIZE: int    = 500  # Characters per chunk (increased to capture full paragraphs)
CHUNK_OVERLAP: int = 50   # Shared characters (increased to prevent chopping sentences in half)

# ── Retrieval ────────────────────────────────────────────────
TOP_K: int = 2   # Number of similar chunks returned per query

# ── IVFFlat ANN index ────────────────────────────────────────
IVFFLAT_LISTS: int = 100   # Number of cluster centroids for the ANN index

# ── Validation: warn if critical values are missing ──────────
def validate_config() -> None:
    """Raise a clear error if critical env vars are not set."""
    missing = []

    # Database password is always required
    if not DB_PASSWORD or DB_PASSWORD == "your_postgres_password_here":
        missing.append("DB_PASSWORD")

    # Check LLM provider specific variables
    for provider_label, provider in [("LLM_PROVIDER", LLM_PROVIDER), ("SQL_LLM_PROVIDER", SQL_LLM_PROVIDER)]:
        if provider == "gemini":
            if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
                if "GEMINI_API_KEY" not in missing:
                    missing.append("GEMINI_API_KEY")
        elif provider == "ollama":
            if not OLLAMA_BASE_URL:
                if "OLLAMA_BASE_URL" not in missing:
                    missing.append("OLLAMA_BASE_URL")
            if not OLLAMA_MODEL:
                if "OLLAMA_MODEL" not in missing:
                    missing.append("OLLAMA_MODEL")
        elif provider == "xai":
            if not XAI_API_KEY or XAI_API_KEY == "your_xai_api_key_here":
                if "XAI_API_KEY" not in missing:
                    missing.append("XAI_API_KEY")
        else:
            raise ValueError(f"Invalid {provider_label}: {provider}. Must be 'gemini', 'ollama', or 'xai'.")

    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Please fill in your .env file."
        )
