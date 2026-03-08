# -*- coding: utf-8 -*-
"""
main.py
========
Interactive CLI for QA_Agent — the online query interface.

RUN AFTER add_data.py has populated the knowledge base.

Features:
  - Interactive question loop
  - Single-query mode (--once "your question")
  - Built-in commands: help, top <n>, clear, exit

Usage:
  python main.py                  # Interactive loop
  python main.py --once "What is RAG?"   # Single query, then exit
"""

import sys
import io

# Force UTF-8 output so special characters render correctly on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import os
import argparse

from config.settings import validate_config, LLM_PROVIDER, GEMINI_MODEL, OLLAMA_MODEL
from graph.langgraph_flow import run_pipeline
from utils.logger import get_logger
from utils.cache import clear_cache, cache_stats
from db.file_store import list_files

logger = get_logger(__name__)

# ── Visual constants ──────────────────────────────────────────────────────────

def _build_banner() -> str:
    if LLM_PROVIDER == "gemini":
        llm_label = f"Gemini API ({GEMINI_MODEL})"
    else:
        llm_label = f"Ollama ({OLLAMA_MODEL})"
    return f"""
+--------------------------------------------------------------+
|              QA_Agent -- Hybrid RAG System                   |
|  Documents (TXT/PDF/DOCX/MD) + Data (CSV/Excel)              |
|  Embeddings: HuggingFace  |  Reasoning: {llm_label:<20}|
+--------------------------------------------------------------+

Type your question and press Enter.
Commands: 'help'  'top <n>'  'clear'  'exit'
"""

BANNER = _build_banner()

HELP_TEXT = """
+-------------------------------------------------------------+
|  <your question>   Ask any question about your documents    |
|                    or structured data files                 |
|                                                             |
|  top <n>           Change retrieval to top-N chunks         |
|                    Example: top 3                           |
|                                                             |
|  cache             Show cache stats                         |
|  cache clear       Clear all cached answers                 |
|                                                             |
|  files             List all raw files stored in DB          |
|                                                             |
|  clear             Clear the terminal screen                |
|  help              Show this help message                   |
|  exit / quit       Quit QA_Agent                            |
+-------------------------------------------------------------+
"""

SEPARATOR = "-" * 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QA_Agent — Hybrid RAG + Data Analysis System"
    )
    parser.add_argument(
        "--once",
        type=str,
        metavar="QUERY",
        help="Ask a single question and exit",
    )
    return parser.parse_args()


def ask(query: str) -> None:
    """Execute the full pipeline for a single query and print the answer."""
    print(f"\n{SEPARATOR}")
    print(f"🔍 Processing: {query}")
    print(SEPARATOR)

    try:
        answer = run_pipeline(query)
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        answer = f"An error occurred: {e}"

    print(f"\n📌 ANSWER:\n{answer}\n")
    print(SEPARATOR)


def interactive_loop() -> None:
    """Run the interactive CLI question loop."""
    print(BANNER)

    while True:
        try:
            user_input = input("💬 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        # ── Built-in commands ─────────────────────────────────────────────
        lower = user_input.lower()

        if lower in ("exit", "quit"):
            print("Goodbye! 👋")
            break

        elif lower == "help":
            print(HELP_TEXT)
            continue

        elif lower == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            print(BANNER)
            continue

        elif lower == "cache clear":
            clear_cache()
            print("✅ Response cache cleared. Next queries will call Gemini fresh.")
            continue

        elif lower == "cache":
            stats = cache_stats()
            print(f"\n📦 Cache Stats:")
            print(f"   Entries : {stats['total_entries']}")
            print(f"   File    : {stats['cache_file']}")
            print(f"   On disk : {'Yes' if stats['cache_exists'] else 'No'}\n")
            continue

        elif lower == "files":
            stored = list_files()
            if not stored:
                print("\n📁 No files stored in the database yet.\n")
            else:
                print(f"\n📁 Raw Files in Database ({len(stored)} total):")
                for f in stored:
                    size_kb = (f['file_size'] or 0) / 1024
                    print(f"   {f['filename']:<35} {f['file_type']:<7} {size_kb:>7.1f} KB  ({f['ingested_at']})")
                print()
            continue

        elif lower.startswith("top "):
            parts = lower.split()
            if len(parts) == 2 and parts[1].isdigit():
                n = int(parts[1])
                # Import settings and patch TOP_K for this session
                import config.settings as cfg
                cfg.TOP_K = n
                print(f"✅ Retrieval set to top-{n} chunks.")
            else:
                print("Usage: top <number>   Example: top 3")
            continue

        # ── Normal query → pipeline ───────────────────────────────────────
        ask(user_input)


def main() -> None:
    args = parse_args()

    # Validate config before doing anything
    try:
        validate_config()
    except EnvironmentError as e:
        logger.error(str(e))
        sys.exit(1)

    if args.once:
        # Single-query mode
        ask(args.once)
    else:
        # Interactive loop
        interactive_loop()


if __name__ == "__main__":
    main()
