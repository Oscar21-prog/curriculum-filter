"""In-memory DOCX parser using python-docx."""

from io import BytesIO
from typing import Any
from zipfile import BadZipFile

import docx
from docx.opc.exceptions import PackageNotFoundError

from cvmatch.core.parsing.exceptions import (
    CorruptedDocumentError,
    EmptyDocumentError,
    PageLimitExceededError,
)
from cvmatch.core.parsing.normalize import normalize_text

_APPROX_WORDS_PER_PAGE = 800


def _count_explicit_page_breaks(document: Any) -> int:
    """Count explicit page-break XML markers to estimate page count."""
    breaks = 0
    for paragraph in document.paragraphs:
        xml_str = paragraph._element.xml
        breaks += xml_str.count('w:type="page"')
        breaks += xml_str.count("lastRenderedPageBreak")
    return breaks + 1


def _has_embedded_images(document: Any) -> bool:
    """Detect embedded inline images without exporting or persisting image bytes."""
    if len(document.inline_shapes) > 0:
        return True
    return any("image" in rel.reltype for rel in document.part.rels.values())


def parse_docx_bytes(content: bytes, *, max_pages: int) -> tuple[str, int, bool]:
    """Parse DOCX bytes strictly in memory.

    Returns (normalized_text, estimated_page_count, has_photo).
    """
    try:
        document = docx.Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, KeyError, ValueError, OSError) as exc:
        raise CorruptedDocumentError(f"Unable to open DOCX document: {exc}") from exc

    has_photo = _has_embedded_images(document)

    chunks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            chunks.append(text)

    for table in document.tables:
        seen_tcs: list[Any] = []
        for row in table.rows:
            row_parts: list[str] = []
            for cell in row.cells:
                if any(cell._tc is seen for seen in seen_tcs):
                    continue
                seen_tcs.append(cell._tc)
                cell_text = cell.text.strip()
                if cell_text:
                    row_parts.append(cell_text)
            if row_parts:
                chunks.append(" | ".join(row_parts))

    normalized = normalize_text("\n".join(chunks))
    if not normalized:
        raise EmptyDocumentError("DOCX document contains no extractable text.")

    explicit_pages = _count_explicit_page_breaks(document)
    word_estimated_pages = max(
        1, (len(normalized.split()) + _APPROX_WORDS_PER_PAGE - 1) // _APPROX_WORDS_PER_PAGE
    )
    estimated_pages = max(explicit_pages, word_estimated_pages)
    if estimated_pages > max_pages:
        raise PageLimitExceededError(
            f"DOCX estimated page count ({estimated_pages}) exceeds maximum limit of {max_pages}."
        )

    return normalized, estimated_pages, has_photo
