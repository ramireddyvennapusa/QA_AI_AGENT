"""
utils/logger.py
===============
Centralized logging setup for QA_Agent.

All modules import `get_logger(__name__)` from here.
Logs are printed to the console with timestamps and log level.
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Create and return a named logger with a consistent format.

    Args:
        name: Typically pass __name__ from the calling module.

    Returns:
        A configured Logger instance.
    """
    logger = logging.getLogger(name)

    # Only add handler once (prevents duplicate log lines if called multiple times)
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        # Console handler — writes to stdout
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)

        # Format: 2024-01-01 12:00:00 | INFO     | module_name | Your message
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
