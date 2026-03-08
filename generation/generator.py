"""
generation/generator.py
========================
Dual-backend LLM wrapper for QA_Agent.

Supports two providers, selected via the LLM_PROVIDER env variable:
  - "gemini"  (default) — Google Gemini API (requires GEMINI_API_KEY)
  - "ollama"             — Local Ollama server (requires Ollama to be running)

The same generate_answer() function is used everywhere in the system —
switching providers requires ONLY a single .env change, no code changes.

Used for:
  1. Query routing     — classify query as "rag" or "data"
  2. SQL generation    — natural language → SQL
  3. Answer generation — context / data results → final answer
"""

from config.settings import (
    LLM_PROVIDER,
    SQL_LLM_PROVIDER,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    XAI_API_KEY,
    XAI_MODEL,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Initialise backends — import each SDK that is referenced by any provider ──
# We check both LLM_PROVIDER and SQL_LLM_PROVIDER so that mixing providers
# (e.g. LLM_PROVIDER=ollama + SQL_LLM_PROVIDER=gemini) works without NameError.

_providers_in_use = {LLM_PROVIDER, SQL_LLM_PROVIDER}

if "gemini" in _providers_in_use:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    logger.info(f"Gemini backend initialised (model={GEMINI_MODEL})")

if "ollama" in _providers_in_use:
    import ollama as _ollama_sdk
    logger.info(f"Ollama backend initialised (model={OLLAMA_MODEL}, url={OLLAMA_BASE_URL})")

if "xai" in _providers_in_use:
    import openai
    xai_client = openai.OpenAI(api_key=XAI_API_KEY, base_url="https://api.x.ai/v1")
    logger.info(f"XAI backend initialised (model={XAI_MODEL})")

_unknown = _providers_in_use - {"gemini", "ollama", "xai"}
if _unknown:
    raise EnvironmentError(
        f"Unknown provider(s): {_unknown}. "
        "Set LLM_PROVIDER / SQL_LLM_PROVIDER to 'gemini', 'ollama', or 'xai' in .env."
    )


# ── Gemini helper ─────────────────────────────────────────────────────────────
def _call_gemini(prompt: str) -> str:
    """Send a prompt to the Gemini API and return the response text."""
    logger.debug(f"[Gemini] Sending prompt: {len(prompt)} chars")
    model = genai.GenerativeModel(model_name=GEMINI_MODEL)
    response = model.generate_content(prompt)
    answer = response.text.strip()
    logger.debug(f"[Gemini] Response received: {len(answer)} chars")
    return answer


# ── Ollama helper ────────────────────────────────────────────────────
def _call_ollama(prompt: str) -> str:
    """Send a prompt to the local Ollama server and return the response text."""
    logger.debug(f"[Ollama] Sending prompt to {OLLAMA_MODEL}: {len(prompt)} chars")
    client = _ollama_sdk.Client(host=OLLAMA_BASE_URL)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 4096}
    )
    answer = response.message.content.strip()
    logger.debug(f"[Ollama] Response received: {len(answer)} chars")
    return answer


def _call_xai(prompt: str) -> str:
    """Send a prompt to the XAI API and return the response text."""
    logger.debug(f"[XAI] Sending prompt to {XAI_MODEL}: {len(prompt)} chars")
    import openai
    # Assuming xai_client is defined globally if xai is enabled
    client = openai.OpenAI(api_key=XAI_API_KEY, base_url="https://api.x.ai/v1")
    response = client.chat.completions.create(
        model=XAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content.strip()
    logger.debug(f"[XAI] Response received: {len(answer)} chars")
    return answer


def _dispatch(prompt: str, provider: str) -> str:
    """Route a prompt to the specified provider backend."""
    if provider == "gemini":
        return _call_gemini(prompt)
    elif provider == "ollama":
        return _call_ollama(prompt)
    elif provider == "xai":
        return _call_xai(prompt)
    else:
        raise EnvironmentError(
            f"Unknown provider='{provider}'. Must be 'gemini', 'ollama', or 'xai'."
        )


# ── Public API ─────────────────────────────────────────────────────
def generate_answer(prompt: str) -> str:
    """
    Send a prompt to the configured LLM backend and return the response text.

    This is the single entry-point used by RAG and routing agents.
    Switching between Gemini and Ollama is done via LLM_PROVIDER in .env.

    Args:
        prompt: A fully formatted prompt string.

    Returns:
        The LLM response text, or a graceful error message string.
    """
    try:
        return _dispatch(prompt, LLM_PROVIDER)
    except Exception as e:
        if LLM_PROVIDER == "gemini": provider_label = "Gemini"
        elif LLM_PROVIDER == "ollama": provider_label = "Ollama"
        else: provider_label = "XAI"
        logger.error(f"{provider_label} API error: {e}")
        return f"[Error contacting {provider_label}: {e}]"


def generate_sql(prompt: str) -> str:
    """
    Send a SQL-generation prompt using the SQL_LLM_PROVIDER backend.

    SQL generation requires a capable model (Gemini recommended). When
    SQL_LLM_PROVIDER='gemini' in .env, this always calls Gemini even if
    the global LLM_PROVIDER is 'ollama', ensuring reliable SQL output.

    When SQL_LLM_PROVIDER != LLM_PROVIDER and the primary call fails with a
    rate-limit / quota error, it automatically falls back to LLM_PROVIDER
    so the system keeps working during Gemini quota exhaustion.

    Args:
        prompt: A fully formatted SQL generation prompt.

    Returns:
        The LLM response text, or a graceful error message string.
    """
    if SQL_LLM_PROVIDER == "gemini": provider_label = "Gemini"
    elif SQL_LLM_PROVIDER == "ollama": provider_label = "Ollama"
    else: provider_label = "XAI"
    logger.info(f"[SQL Generator] Using {provider_label} (SQL_LLM_PROVIDER={SQL_LLM_PROVIDER})")
    try:
        return _dispatch(prompt, SQL_LLM_PROVIDER)
    except Exception as e:
        err_str = str(e)
        # Check for rate-limit / quota errors and fall back to global LLM_PROVIDER
        is_quota_error = "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower()
        if is_quota_error and SQL_LLM_PROVIDER != LLM_PROVIDER:
            logger.warning(
                f"[SQL Generator] {provider_label} quota exceeded. "
                f"Falling back to {LLM_PROVIDER}..."
            )
            try:
                return _dispatch(prompt, LLM_PROVIDER)
            except Exception as fallback_err:
                logger.error(f"[SQL Generator] Fallback also failed: {fallback_err}")
                return f"[Error contacting fallback {LLM_PROVIDER} for SQL: {fallback_err}]"
        logger.error(f"{provider_label} SQL generation error: {e}")
        return f"[Error contacting {provider_label} for SQL: {e}]"
