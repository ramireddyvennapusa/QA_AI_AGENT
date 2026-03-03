"""
db/connection.py
================
Manages the PostgreSQL database connection for QA_Agent.

This module provides a simple function to get a psycopg2 connection
using credentials loaded from the central config. It's used by every
database-touching module so connection details stay in one place.
"""

import psycopg2
from psycopg2.extensions import connection as PsycopgConnection

from config.settings import DB_NAME, DB_USER, DB_PASSWORD, DB_HOST, DB_PORT
from utils.logger import get_logger

logger = get_logger(__name__)


def get_connection() -> PsycopgConnection:
    """
    Open and return a new psycopg2 database connection.

    Returns:
        An active PostgreSQL connection object.

    Raises:
        psycopg2.OperationalError: If the database is unreachable or credentials are wrong.
    """
    try:
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
        )
        logger.debug(f"Connected to PostgreSQL database '{DB_NAME}' on {DB_HOST}:{DB_PORT}")
        return conn
    except psycopg2.OperationalError as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        raise
