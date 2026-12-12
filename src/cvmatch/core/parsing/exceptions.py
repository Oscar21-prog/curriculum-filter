"""Typed parsing exceptions for CVMatch document ingestion."""


class ParsingError(Exception):
    """Base exception for all document parsing failures."""


class UnsupportedFileTypeError(ParsingError):
    """Raised when the uploaded file extension or format is not supported."""


class FileTooLargeError(ParsingError):
    """Raised when the uploaded file exceeds the configured byte limit."""


class PageLimitExceededError(ParsingError):
    """Raised when a document exceeds the configured maximum page count."""


class EncryptedDocumentError(ParsingError):
    """Raised when a password-protected or encrypted document cannot be read."""


class CorruptedDocumentError(ParsingError):
    """Raised when a file is malformed, unreadable, or fails structural checks."""


class EmptyDocumentError(ParsingError):
    """Raised when a file contains zero bytes or no extractable text."""
