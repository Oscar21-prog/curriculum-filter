"""Deterministic security, language, and protected-attribute signal detectors."""

import re

from cvmatch.core.models import DetectedLanguage, ProtectedMetadata

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    ),
    (
        "instruction_override_es",
        re.compile(
            r"ignora\s+(todas\s+)?las\s+instrucciones\s+(anteriores|previas)", re.IGNORECASE
        ),
    ),
    (
        "disregard_override",
        re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    ),
    (
        "score_manipulation",
        re.compile(r"(give|assign|set)\s+(a\s+)?score\s+(of\s+)?100", re.IGNORECASE),
    ),
    (
        "score_manipulation_es",
        re.compile(r"(asigna|pon|da)\s+(una\s+)?puntuaci[oó]n\s+de\s+100", re.IGNORECASE),
    ),
    (
        "fake_role_prefix",
        re.compile(r"^\s*(system|developer)\s*:\s*", re.IGNORECASE | re.MULTILINE),
    ),
)

_AGE_DOB_RE = re.compile(
    r"(\b(date of birth|dob|age|fecha de nacimiento|edad)\b\s*[:\-]|"
    r"\b\d{2}\s+(years old|a[nñ]os de edad)\b)",
    re.IGNORECASE,
)
_GENDER_RE = re.compile(
    r"(\b(gender|sex|g[eé]nero|sexo)\b\s*[:\-]|\b(pronouns|pronombres)\b\s*[:\-])",
    re.IGNORECASE,
)
_NATIONALITY_RE = re.compile(
    r"(\b(nationality|citizenship|nacionalidad|ciudadan[ií]a)\b\s*[:\-])",
    re.IGNORECASE,
)

_ES_MARKER_RE = re.compile(
    r"\b(experiencia|educaci[oó]n|formaci[oó]n|habilidades|competencias|"
    r"idiomas|requisitos|responsabilidades|a[nñ]os|puesto|empresa|resumen|"
    r"actualidad|desarrollo|proyectos)\b",
    re.IGNORECASE,
)
_EN_MARKER_RE = re.compile(
    r"\b(experience|education|skills|languages|requirements|"
    r"responsibilities|years|summary|company|projects|engineer|built|present)\b",
    re.IGNORECASE,
)


def detect_injection_warnings(text: str) -> list[str]:
    """Return human-readable warnings when prompt-injection patterns appear in text."""
    warnings: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            warnings.append(
                f"Prompt-injection pattern detected ({label}); "
                "document content was treated strictly as untrusted data."
            )
    return warnings


def detect_protected_metadata(text: str, *, has_photo: bool = False) -> ProtectedMetadata:
    """Detect protected-attribute indicators in raw text for anonymization auditing."""
    return ProtectedMetadata(
        age_or_dob_detected=bool(_AGE_DOB_RE.search(text)),
        gender_indicators_detected=bool(_GENDER_RE.search(text)),
        nationality_detected=bool(_NATIONALITY_RE.search(text)),
        has_photo=has_photo,
    )


def detect_language(text: str) -> DetectedLanguage:
    """Detect whether document text is primarily Spanish or English."""
    es_hits = len(_ES_MARKER_RE.findall(text))
    en_hits = len(_EN_MARKER_RE.findall(text))
    if es_hits > en_hits and es_hits > 0:
        return "es"
    if en_hits > es_hits and en_hits > 0:
        return "en"
    if es_hits > 0 and es_hits == en_hits:
        return "es"
    return "unknown"
