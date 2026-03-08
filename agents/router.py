"""
agents/router.py
================
Rule-based query router for QA_Agent.

Uses a LOCAL keyword/pattern classifier — ZERO Gemini API calls for routing.

HOW IT WORKS:
  1. If no structured data tables exist → always "rag" (no point checking)
  2. Check the query against DATA_KEYWORDS patterns (local, instant, no API)
  3. Return "rag" or "data"

KEYWORD CATEGORIES COVERED:
  - Aggregation        (total, sum, average, count, tally...)
  - Comparison/Ranking (highest, lowest, top N, rank, compare...)
  - Financial/Business (revenue, sales, profit, invoice, budget...)
  - Date/Time          (monthly, yearly, quarterly, since, between dates...)
  - Listing/Grouping   (list all, show all, group by, breakdown, per...)
  - Statistical        (median, mode, variance, std dev, percentile...)
  - Record lookup      (find, fetch, get, retrieve, give me, entries where...)
  - SQL-like phrasing  (greater than, less than, equal to, filter, where...)

API SAVINGS:
  - Was: 1 Gemini call per query (routing)
  - Now: 0 Gemini calls — routing is fully local
"""

import re
from retrieval.hybrid_retriever import get_available_data_tables
from utils.logger import get_logger

logger = get_logger(__name__)

# Valid route labels
ROUTE_RAG  = "rag"
ROUTE_DATA = "data"
ROUTE_CHITCHAT = "chitchat"

# ── Chit-chat keyword patterns (regex, case-insensitive) ────────────────────
_CHITCHAT_PATTERNS = [
    r"^(hi|hello|hey|greetings|good morning|good afternoon|good evening|yo)\b",
    r"^how are you\b",
    r"^(thanks|thank you)\b",
    r"^what can you do\b",
]

_compiled_chitchat_patterns = [re.compile(p, re.IGNORECASE) for p in _CHITCHAT_PATTERNS]

# ── Data keyword patterns (regex, case-insensitive) ───────────────────────────
# Each pattern targets a common way users ask about tabular / structured data.
_DATA_PATTERNS = [

    # ── Aggregation ──────────────────────────────────────────────────────────
    r"\btotal\b",
    r"\bsum\b",
    r"\badd up\b",
    r"\btally\b",
    r"\baggregate\b",
    r"\baverage\b",
    r"\bavg\b",
    r"\bmean\b",
    r"\bcount\b",
    r"\bhow many\b",
    r"\bhow much\b",
    r"\bnumber of\b",
    r"\bquantity\b",
    r"\bvolume of\b",

    # ── Comparison & Ranking ─────────────────────────────────────────────────
    r"\bhighest\b",
    r"\blowest\b",
    r"\bmost\b",
    r"\bleast\b",
    r"\bmaximum\b",
    r"\bminimum\b",
    r"\b\bmax\b",
    r"\bmin\b",
    r"\btop\s+\d+\b",
    r"\bbottom\s+\d+\b",
    r"\branking\b",
    r"\branked\b",
    r"\brank\b",
    r"\bbest\b",
    r"\bworst\b",
    r"\blargest\b",
    r"\bsmallest\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference between\b",
    r"\bversus\b",
    r"\bvs\b",

    # ── Financial & Business ─────────────────────────────────────────────────
    r"\brevenue\b",
    r"\bsales\b",
    r"\bprofit\b",
    r"\bloss\b",
    r"\bunits sold\b",
    r"\bunits\b",
    r"\bprice\b",
    r"\bcost\b",
    r"\bamount\b",
    r"\bmargin\b",
    r"\bdiscount\b",
    r"\binvoice\b",
    r"\border\b",
    r"\btransaction\b",
    r"\bpayment\b",
    r"\bexpense\b",
    r"\bbudget\b",
    r"\bearnings\b",
    r"\bincome\b",
    r"\bspend\b",
    r"\bspending\b",
    r"\bstock\b",
    r"\binventory\b",
    r"\bshipment\b",

    # ── Date & Time ──────────────────────────────────────────────────────────
    r"\bmonthly\b",
    r"\byearly\b",
    r"\bannually\b",
    r"\bquarterly\b",
    r"\bweekly\b",
    r"\bdaily\b",
    r"\bper month\b",
    r"\bper year\b",
    r"\bper quarter\b",
    r"\bper week\b",
    r"\bper day\b",
    r"\bin \d{4}\b",
    r"\bsince\b",
    r"\bbetween \w+ and \w+\b",
    r"\bdate range\b",
    r"\blast month\b",
    r"\blast year\b",
    r"\blast quarter\b",
    r"\bthis year\b",
    r"\bthis month\b",
    r"\byear to date\b",
    r"\bytd\b",

    # ── Listing & Grouping ───────────────────────────────────────────────────
    r"\blist all\b",
    r"\blist the\b",
    r"\bshow all\b",
    r"\bshow me\b",
    r"\bgive me\b",
    r"\bfetch all\b",
    r"\bget all\b",
    r"\ball records\b",
    r"\ball entries\b",
    r"\bby region\b",
    r"\bby category\b",
    r"\bby product\b",
    r"\bby month\b",
    r"\bby year\b",
    r"\bby date\b",
    r"\bby country\b",
    r"\bby city\b",
    r"\bby department\b",
    r"\bby type\b",
    r"\bby status\b",
    r"\bby customer\b",
    r"\bgroup by\b",
    r"\bgrouped by\b",
    r"\bbreakdown\b",
    r"\bdistribution\b",
    r"\bper region\b",
    r"\bper category\b",
    r"\bper product\b",
    r"\bsegmented by\b",
    r"\bsplit by\b",
    r"\bbroken down by\b",

    # ── Statistical ──────────────────────────────────────────────────────────
    r"\bmedian\b",
    r"\bmode\b",
    r"\bvariance\b",
    r"\bstd dev\b",
    r"\bstandard deviation\b",
    r"\bpercentile\b",
    r"\boutlier\b",
    r"\bcorrelation\b",
    r"\btrend\b",
    r"\bgrowth rate\b",
    r"\brate of\b",
    r"\bpercentage\b",
    r"\bproportion\b",
    r"\bratio\b",
    r"\bshare of\b",

    # ── Record Lookup (filter by value) ──────────────────────────────────────
    r"\bwhere\b",
    r"\bwhose\b",
    r"\bfind .{0,30} with\b",
    r"\bentries where\b",
    r"\brecords where\b",
    r"\brows where\b",
    r"\bwith value\b",
    r"\bequal to\b",
    r"\bgreater than\b",
    r"\bmore than\b",
    r"\bless than\b",
    r"\bunder\b",
    r"\babove\b",
    r"\bbelow\b",
    r"\bexceeds?\b",
    r"\bat least\b",
    r"\bat most\b",

    # ── SQL-like Phrasing ────────────────────────────────────────────────────
    r"\bfilter\b",
    r"\bselect\b",
    r"\bquery\b",
    r"\bsort by\b",
    r"\border by\b",
    r"\bsorted by\b",
    r"\bdescending\b",
    r"\bascending\b",
    r"\bdistinct\b",
    r"\bunique values\b",
    r"\bhaving\b",
    r"\bjoin\b",
    r"\bfrom the table\b",
    r"\bin the database\b",
    r"\bin the data\b",
    r"\bin the dataset\b",
    r"\bfrom the dataset\b",
]

# Pre-compile all patterns once for efficiency
_compiled_patterns = [re.compile(p, re.IGNORECASE) for p in _DATA_PATTERNS]


def _is_data_query(query: str) -> bool:
    """
    Return True if the query matches any DATA keyword patterns.

    Args:
        query: The user's natural language question.

    Returns:
        True if the query looks like a data/analytics question.
    """
    for pattern in _compiled_patterns:
        if pattern.search(query):
            logger.debug(f"[Router] Data keyword matched: '{pattern.pattern}'")
            return True
    return False


def route_query(query: str) -> str:
    """
    Classify a user query and return the appropriate route — NO API call.

    Algorithm:
      1. Check if data tables exist in the DB. If none → always RAG.
      2. Run local keyword matching against the query.
      3. Return "data" if keywords match, "rag" otherwise.

    Args:
        query: The user's natural language question.

    Returns:
        "rag" or "data" (always lowercase, always one of these two).
    """
    # Step 1: Check if data tables exist at all
    available_tables = get_available_data_tables()
    if not available_tables:
        logger.info("[Router] No data tables found — routing to RAG (local decision).")
        return ROUTE_RAG

    # Step 1.5: Local Chit-Chat classification
    for pattern in _compiled_chitchat_patterns:
        if pattern.search(query):
            logger.info(f"[Router] CHITCHAT route — greeting detected.")
            return ROUTE_CHITCHAT

    # Step 2: Local keyword classification (no API call)
    if _is_data_query(query):
        logger.info(f"[Router] DATA route — keyword match (tables: {available_tables})")
        return ROUTE_DATA

    # Step 3: Default to RAG for everything else
    logger.info("[Router] RAG route — no data keywords detected (local decision).")
    return ROUTE_RAG
