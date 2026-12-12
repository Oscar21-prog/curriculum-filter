"""In-memory plain text parser with encoding fallback and binary rejection."""

from cvmatch.core.parsing.exceptions import CorruptedDocumentError, EmptyDocumentError
from cvmatch.core.parsing.normalize import normalize_text


def parse_txt_bytes(content: bytes) -> str:
    """Decode TXT bytes strictly in memory and normalize whitespace."""
    if b"\x00" in content:
        raise CorruptedDocumentError("TXT file appears to contain binary null bytes.")

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise CorruptedDocumentError("Unable to decode TXT file with supported text encodings.")

    normalized = normalize_text(decoded)
    if not normalized:
        raise EmptyDocumentError("TXT document is empty.")
    return normalized
