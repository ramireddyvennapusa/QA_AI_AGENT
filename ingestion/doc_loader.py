"""
ingestion/doc_loader.py
=======================
Document loader for unstructured file types: TXT, PDF, DOCX, MD.

Now returns a (text, metadata) tuple so the pipeline can store rich
metadata alongside each chunk in the database.

Metadata dict includes:
  file_type  — file extension e.g. ".pdf"

Supported formats:
  .txt  → read directly as UTF-8
  .md   → same as .txt (Markdown is plain text)
  .pdf  → extracted via pypdf
  .docx → extracted via python-docx
"""

from pathlib import Path
from typing import Tuple, Dict, Any

from utils.logger import get_logger

logger = get_logger(__name__)

# Type alias for metadata dict
DocMetadata = Dict[str, Any]


def load_txt(file_path: str) -> Tuple[str, DocMetadata]:
    """Load a plain text or Markdown file."""
    path = Path(file_path)
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    logger.debug(f"Loaded TXT/MD: {path.name} ({len(text)} chars)")
    return text, {"file_type": path.suffix.lower()}


def load_pdf(file_path: str) -> Tuple[str, DocMetadata]:
    """
    Load all pages from a PDF file using pypdf.

    Pages are joined with a newline separator.
    """
    try:
        import pypdf
    except ImportError:
        raise ImportError("pypdf is required for PDF support. Run: pip install pypdf")

    path = Path(file_path)
    text_parts = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        total_pages = len(reader.pages)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
            logger.debug(f"  PDF page {page_num + 1}/{total_pages}: {len(page_text)} chars")

    text = "\n".join(text_parts)
    logger.debug(f"Loaded PDF: {path.name} ({len(text)} chars total)")
    return text, {"file_type": ".pdf"}


def load_docx(file_path: str) -> Tuple[str, DocMetadata]:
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

    path = Path(file_path)
    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    text = "\n".join(paragraphs)
    logger.debug(f"Loaded DOCX: {path.name} ({len(text)} chars)")
    return text, {"file_type": ".docx"}


# ── Dispatcher ────────────────────────────────────────────────────────────────

_LOADERS = {
    ".txt":  load_txt,
    ".md":   load_txt,   # Markdown is plain text
    ".pdf":  load_pdf,
    ".docx": load_docx,
}

SUPPORTED_DOC_EXTENSIONS = set(_LOADERS.keys())


def load_document(file_path: str) -> Tuple[str, DocMetadata]:
    """
    Detect the file type and load its text content + metadata.

    Args:
        file_path: Absolute or relative path to the document.

    Returns:
        A (text, metadata) tuple where:
          - text is the extracted plain text as a single string
          - metadata is a dict with at least {"file_type": ".ext"}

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
