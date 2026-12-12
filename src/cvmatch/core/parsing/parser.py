"""Unified in-memory document parsing entrypoint."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cvmatch.config import get_settings
from cvmatch.core.parsing.docx_parser import parse_docx_bytes
from cvmatch.core.parsing.exceptions import (
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from cvmatch.core.parsing.pdf_parser import parse_pdf_bytes
from cvmatch.core.parsing.txt_parser import parse_txt_bytes

SupportedFormat = Literal["pdf", "docx", "txt"]


class ParsedDocument(BaseModel):
    """Result of in-memory parsing before structured LLM extraction."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    file_format: SupportedFormat
    page_count: int | None = Field(default=None, ge=1)
    has_photo: bool = False
    char_count: int = Field(ge=1)


def parse_document(
    content: bytes,
    filename: str,
    *,
    max_size_bytes: int | None = None,
    max_pages: int | None = None,
) -> ParsedDocument:
    """Parse uploaded PDF, DOCX, or TXT bytes strictly in memory (never persisted to disk)."""
    settings = get_settings()
    size_limit = (
        max_size_bytes if max_size_bytes is not None else settings.max_upload_size_mb * 1024 * 1024
    )
    page_limit = max_pages if max_pages is not None else settings.max_resume_pages

    if len(content) == 0:
        raise EmptyDocumentError("Uploaded file is empty (0 bytes).")
    if len(content) > size_limit:
        raise FileTooLargeError(
            f"File size ({len(content)} bytes) exceeds limit of {size_limit} bytes."
        )

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text, page_count, has_photo = parse_pdf_bytes(content, max_pages=page_limit)
        file_format: SupportedFormat = "pdf"
    elif ext == ".docx":
        text, page_count, has_photo = parse_docx_bytes(content, max_pages=page_limit)
        file_format = "docx"
    elif ext == ".txt":
        text = parse_txt_bytes(content)
        page_count = None
        has_photo = False
        file_format = "txt"
    else:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or '<none>'}'. Supported formats: .pdf, .docx, .txt."
        )

    return ParsedDocument(
        text=text,
        file_format=file_format,
        page_count=page_count,
        has_photo=has_photo,
        char_count=len(text),
    )
