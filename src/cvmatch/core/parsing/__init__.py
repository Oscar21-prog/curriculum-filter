"""In-memory document parsing utilities for PDF, DOCX, and TXT files."""

from cvmatch.core.parsing.exceptions import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    PageLimitExceededError,
    ParsingError,
    UnsupportedFileTypeError,
)
from cvmatch.core.parsing.normalize import normalize_text
from cvmatch.core.parsing.parser import ParsedDocument, SupportedFormat, parse_document

__all__ = [
    "CorruptedDocumentError",
    "EmptyDocumentError",
    "EncryptedDocumentError",
    "FileTooLargeError",
    "PageLimitExceededError",
    "ParsedDocument",
    "ParsingError",
    "SupportedFormat",
    "UnsupportedFileTypeError",
    "normalize_text",
    "parse_document",
]
