"""Resume PDF-to-text extraction with fallback for messy layouts.

Strategy
--------
1. **pdfplumber** (primary): Good at preserving reading order, handles
   tables and multi-column layouts reasonably well.
2. **pdfminer** (fallback): When pdfplumber returns very little text
   (threshold: < 50 chars per page on average), retry with pdfminer's
   ``extract_text`` which uses a different layout algorithm.

Both approaches work on text-based PDFs. Scanned (image-only) PDFs need
OCR, which is out of scope for Day 3 — the parser returns an empty string
and logs a warning so the caller can surface a "please upload a text PDF"
message.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pdfplumber
from pdfminer.high_level import extract_text as pdfminer_extract

logger = logging.getLogger("resume.parser")

# If pdfplumber averages fewer than this many chars per page, we fall back.
MIN_CHARS_PER_PAGE = 50

# Maximum pages to process (resumes should be 1-3 pages).
MAX_PAGES = 10


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract readable text from a PDF resume.

    Returns the cleaned text, or an empty string if extraction fails
    (scanned PDF, encrypted, corrupt, etc.).

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF file.

    Returns
    -------
    str
        Extracted text, cleaned of excessive whitespace. Empty string on
        failure.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Resume PDF not found: {pdf_path}")

    # --- Primary: pdfplumber ---
    text = _extract_with_pdfplumber(pdf_path)
    page_count = _count_pages(pdf_path)

    if page_count > 0 and len(text) / max(page_count, 1) >= MIN_CHARS_PER_PAGE:
        logger.info(
            "pdfplumber extracted %d chars from %d pages (%s)",
            len(text), page_count, pdf_path.name,
        )
        return _clean_text(text)

    # --- Fallback: pdfminer ---
    logger.info(
        "pdfplumber returned only %d chars for %d pages — trying pdfminer (%s)",
        len(text), page_count, pdf_path.name,
    )
    fallback_text = _extract_with_pdfminer(pdf_path)

    if len(fallback_text.strip()) > len(text.strip()):
        logger.info(
            "pdfminer recovered %d chars (vs pdfplumber's %d) for %s",
            len(fallback_text), len(text), pdf_path.name,
        )
        return _clean_text(fallback_text)

    # pdfminer didn't do better — return whatever we got.
    if text.strip():
        return _clean_text(text)

    logger.warning(
        "Both extractors returned near-empty text for %s — "
        "likely a scanned/image PDF (OCR not supported yet)",
        pdf_path.name,
    )
    return ""


def _extract_with_pdfplumber(pdf_path: Path) -> str:
    """Extract text using pdfplumber (good at layout-aware extraction)."""
    try:
        pages_text: list[str] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages[:MAX_PAGES]):
                page_text = page.extract_text() or ""
                pages_text.append(page_text)
        return "\n\n".join(pages_text)
    except Exception as exc:
        logger.warning("pdfplumber failed on %s: %s", pdf_path.name, exc)
        return ""


def _extract_with_pdfminer(pdf_path: Path) -> str:
    """Extract text using pdfminer (different layout algorithm, good fallback)."""
    try:
        return pdfminer_extract(str(pdf_path), maxpages=MAX_PAGES)
    except Exception as exc:
        logger.warning("pdfminer failed on %s: %s", pdf_path.name, exc)
        return ""


def _count_pages(pdf_path: Path) -> int:
    """Count PDF pages without extracting text."""
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            return len(pdf.pages)
    except Exception:
        return 0


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip artifacts from extracted text.

    - Collapses runs of 3+ newlines into 2 (section breaks)
    - Collapses runs of spaces/tabs into single spaces
    - Strips leading/trailing whitespace per line
    - Removes common PDF artifacts (page numbers, headers/footers)
    """
    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse horizontal whitespace runs (tabs, multiple spaces).
    text = re.sub(r"[^\S\n]+", " ", text)
    # Strip each line.
    lines = [line.strip() for line in text.splitlines()]
    # Remove very short lines that look like page numbers.
    lines = [
        line for line in lines
        if not (len(line) <= 3 and line.strip().isdigit())
    ]
    return "\n".join(lines).strip()
