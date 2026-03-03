"""
ingestion/doc_loader.py
=======================
Document loader for unstructured file types: TXT, PDF, DOCX, MD.

Each loader function accepts a file path and returns a single string
containing all extracted text from the document.

Supported formats:
  .txt  → read directly as UTF-8
  .md   → same as .txt (Markdown is plain text)
  .pdf  → extracted via pypdf
  .docx → extracted via python-docx
"""

import os
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


def load_txt(file_path: str) -> str:
    """Load a plain text or Markdown file."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    logger.debug(f"Loaded TXT/MD: {file_path} ({len(text)} chars)")
    return text


def load_pdf(file_path: str) -> str:
    """
    Load all pages from a PDF file using pypdf.

    Pages are joined with a newline separator.
    """
    try:
        import pypdf
    except ImportError:
        raise ImportError("pypdf is required for PDF support. Run: pip install pypdf")

    text_parts = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
            logger.debug(f"  PDF page {page_num + 1}: {len(page_text)} chars")

    text = "\n".join(text_parts)
    logger.debug(f"Loaded PDF: {file_path} ({len(text)} chars total)")
    return text


def load_docx(file_path: str) -> str:
    """
    Load text from a Word (.docx) document using python-docx.

    Extracts paragraph text; tables are not extracted.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX support. Run: pip install python-docx"
        )

    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    text = "\n".join(paragraphs)
    logger.debug(f"Loaded DOCX: {file_path} ({len(text)} chars)")
    return text


# ── Dispatcher ────────────────────────────────────────────────────────────────

_LOADERS = {
    ".txt":  load_txt,
    ".md":   load_txt,   # Markdown is plain text
    ".pdf":  load_pdf,
    ".docx": load_docx,
}

SUPPORTED_DOC_EXTENSIONS = set(_LOADERS.keys())


def load_document(file_path: str) -> str:
    """
    Detect the file type and load its text content.

    Args:
        file_path: Absolute or relative path to the document.

    Returns:
        Extracted plain text as a single string.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)

    if loader is None:
        raise ValueError(
            f"Unsupported document type: '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_DOC_EXTENSIONS)}"
        )

    logger.info(f"Loading document: {path.name} (type={ext})")
    return loader(str(path))
