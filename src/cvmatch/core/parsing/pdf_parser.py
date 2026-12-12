"""In-memory PDF parser using PyMuPDF with column-aware block ordering."""

from typing import Any, cast

import pymupdf

from cvmatch.core.parsing.exceptions import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    PageLimitExceededError,
)
from cvmatch.core.parsing.normalize import normalize_text

TextBlock = tuple[float, float, float, float, str]


def _order_page_blocks(blocks: list[TextBlock], page_width: float) -> list[str]:
    """Order PDF text blocks cleanly, separating two-column layouts when detected."""
    if not blocks:
        return []

    midpoint = page_width * 0.5
    left_blocks: list[TextBlock] = []
    right_blocks: list[TextBlock] = []
    wide_blocks: list[TextBlock] = []

    for block in blocks:
        x0, _y0, x1, _y1, _text = block
        width = x1 - x0
        if width > page_width * 0.62 or (x0 < midpoint * 0.85 and x1 > midpoint * 1.15):
            wide_blocks.append(block)
        elif x1 <= midpoint * 1.06:
            left_blocks.append(block)
        elif x0 >= midpoint * 0.94:
            right_blocks.append(block)
        else:
            wide_blocks.append(block)

    # Treat as two-column layout only when both left and right columns hold multiple blocks.
    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        col_top = min(b[1] for b in left_blocks + right_blocks)
        col_bottom = max(b[3] for b in left_blocks + right_blocks)

        top_wide = sorted((b for b in wide_blocks if b[1] < col_top), key=lambda b: (b[1], b[0]))
        mid_wide = sorted(
            (b for b in wide_blocks if col_top <= b[1] <= col_bottom),
            key=lambda b: (b[1], b[0]),
        )
        bottom_wide = sorted(
            (b for b in wide_blocks if b[1] > col_bottom), key=lambda b: (b[1], b[0])
        )
        left_sorted = sorted(left_blocks, key=lambda b: (b[1], b[0]))
        right_sorted = sorted(right_blocks, key=lambda b: (b[1], b[0]))
        ordered = top_wide + left_sorted + right_sorted + mid_wide + bottom_wide
        return [b[4] for b in ordered]

    single_col = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
    return [b[4] for b in single_col]


def parse_pdf_bytes(content: bytes, *, max_pages: int) -> tuple[str, int, bool]:
    """Parse PDF bytes strictly in memory.

    Returns (normalized_text, page_count, has_photo).
    """
    try:
        doc: Any = cast(Any, pymupdf).open(stream=content, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError(f"Unable to open PDF document: {exc}") from exc

    try:
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            raise EncryptedDocumentError("Encrypted or password-protected PDFs are not supported.")

        page_count = len(doc)
        if page_count == 0:
            raise EmptyDocumentError("PDF document contains no pages.")
        if page_count > max_pages:
            raise PageLimitExceededError(
                f"PDF has {page_count} pages, exceeding the maximum limit of {max_pages}."
            )

        page_texts: list[str] = []
        has_photo = False

        for page in doc:
            if page.get_images(full=False):
                has_photo = True

            raw_blocks = page.get_text("blocks")
            text_blocks: list[TextBlock] = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]))
                for b in raw_blocks
                if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip()
            ]
            ordered_chunks = _order_page_blocks(text_blocks, float(page.rect.width))
            if ordered_chunks:
                page_texts.append("\n".join(ordered_chunks))
            else:
                fallback = str(page.get_text("text") or "").strip()
                if fallback:
                    page_texts.append(fallback)
    finally:
        doc.close()

    normalized = normalize_text("\n\n".join(page_texts))
    if not normalized:
        raise EmptyDocumentError("PDF document contains no extractable text.")
    return normalized, page_count, has_photo
