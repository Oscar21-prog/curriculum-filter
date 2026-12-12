"""Deterministic PII and protected-attribute redaction for Recruiter mode."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable

from cvmatch.core.models import (
    AnonymizationReport,
    AnonymizedCVData,
    CertificationItem,
    CVData,
    EducationItem,
    ExperienceItem,
    LanguageProficiency,
    ProjectItem,
)

_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_URL_RE = re.compile(r"(?i)(?:https?://|www\.)[^\s<>]+")
_DATE_ATOM = (
    r"(?:(?:19|20)\d{2}(?:[-/](?:0?[1-9]|1[0-2]))?|"
    r"(?:0?[1-9]|1[0-2])/\d{4})"
)
_DATE_CURRENT = r"(?:present|actual|actualidad|presente|current)"
_DATE_PROTECT_RE = re.compile(
    rf"(?<!\w)(?:{_DATE_ATOM}(?:\s*(?:[-–—]|to|a)\s*(?:{_DATE_ATOM}|{_DATE_CURRENT}))?)(?!\w)",
    re.IGNORECASE,
)
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+\d[\d\s().-]*\d|\(?\d{1,4}\)?(?:[\s.-]+\d{1,4}){2,4}|\d{9,15})(?!\w)"
)
_AGE_RE = re.compile(r"(?i)\b(?:age|edad)\s*[:\-]?\s*\d{1,3}\b")
_DOB_RE = re.compile(
    r"(?i)\b(?:date\s+of\s+birth|dob|born|fecha\s+de\s+nacimiento|nacido(?:a)?)"
    r"\s*[:\-]?\s*(?:\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|(?:19|20)\d{2})\b"
)
_GENDER_RE = re.compile(
    r"(?i)\b(?:male|female|man|woman|non[- ]binary|nonbinary|masculino|femenino|"
    r"hombre|mujer|no\s+binario)\b"
)
_NATIONALITY_RE = re.compile(
    r"(?i)\b(?:nationality|nacionalidad)\s*[:\-]?\s*[A-Za-zÀ-ÿ-]+"
    r"(?:\s+[A-Za-zÀ-ÿ-]+){0,2}"
)

_PLACEHOLDERS = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "url": "[REDACTED_URL]",
    "name": "[REDACTED_NAME]",
    "location": "[REDACTED_LOCATION]",
    "age": "[REDACTED_AGE]",
    "gender": "[REDACTED_GENDER]",
    "nationality": "[REDACTED_NATIONALITY]",
}


def _normalize_for_match(value: str) -> str:
    """Normalize case and accents without changing the source text itself."""
    decomposed = unicodedata.normalize("NFKD", value).casefold()
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _normalized_with_map(value: str) -> tuple[str, list[int]]:
    """Return normalized text and an index for each normalized character."""
    normalized_parts: list[str] = []
    original_indexes: list[int] = []
    for index, character in enumerate(value):
        normalized = _normalize_for_match(character)
        normalized_parts.append(normalized)
        original_indexes.extend([index] * len(normalized))
    return "".join(normalized_parts), original_indexes


def _replace_terms(value: str, terms: Iterable[str], replacement: str) -> tuple[str, int]:
    """Replace whole accent-insensitive terms while preserving unrelated text."""
    normalized_terms = sorted(
        {_normalize_for_match(term.strip()) for term in terms if term.strip()},
        key=len,
        reverse=True,
    )
    normalized_value, indexes = _normalized_with_map(value)
    if not normalized_terms or not normalized_value:
        return value, 0

    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(term) for term in normalized_terms) + r")(?!\w)"
    )
    matches = list(pattern.finditer(normalized_value))
    for match in reversed(matches):
        start = indexes[match.start()]
        end = indexes[match.end() - 1] + 1
        value = value[:start] + replacement + value[end:]
    return value, len(matches)


def _replace_pattern(
    value: str, pattern: re.Pattern[str], replacement: str, counts: dict[str, int], category: str
) -> str:
    """Replace a regex and count matches without recording their original values."""
    value, count = pattern.subn(replacement, value)
    if count:
        counts[category] = counts.get(category, 0) + count
    return value


def _protect_dates(value: str) -> tuple[str, dict[str, str]]:
    """Temporarily protect date tokens and ranges from phone matching."""
    protected: dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        marker = f"\ue100{chr(0xE200 + len(protected))}\ue101"
        protected[marker] = match.group(0)
        return marker

    return _DATE_PROTECT_RE.sub(replace, value), protected


def _restore_dates(value: str, protected: dict[str, str]) -> str:
    """Restore date tokens after phone matching has finished."""
    for marker, original in protected.items():
        value = value.replace(marker, original)
    return value


def _redact_phones(value: str, counts: dict[str, int]) -> str:
    """Redact phone-like sequences with nine to fifteen digits."""

    def replace(match: re.Match[str]) -> str:
        candidate = match.group(0)
        digit_count = len(re.sub(r"\D", "", candidate))
        if not 9 <= digit_count <= 15 or _DATE_PROTECT_RE.fullmatch(candidate):
            return candidate
        counts["phone"] = counts.get("phone", 0) + 1
        return _PLACEHOLDERS["phone"]

    return _PHONE_CANDIDATE_RE.sub(replace, value)


def _technology_terms(cv: CVData) -> list[str]:
    """Collect technology spellings that must survive name-part replacement."""
    terms = list(cv.technical_skills)
    terms.extend(technology for item in cv.experience for technology in item.technologies)
    terms.extend(technology for item in cv.projects for technology in item.technologies)
    return [term for term in terms if term.strip()]


def _protect_terms(value: str, terms: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Temporarily protect known technologies from false-positive name redaction."""
    protected: dict[str, str] = {}
    for index, term in enumerate(
        sorted({term.strip() for term in terms if term.strip()}, key=len, reverse=True)
    ):
        marker = f"\ue000{index}\ue001"
        value, count = _replace_terms(value, [term], marker)
        if count:
            protected[marker] = term
    return value, protected


def _restore_terms(value: str, protected: dict[str, str]) -> str:
    """Restore technology spellings after PII terms have been replaced."""
    for marker, original in protected.items():
        value = value.replace(marker, original)
    return value


def _name_parts(full_name: str | None) -> list[str]:
    """Return meaningful alphabetic name parts, excluding short initials."""
    if not full_name:
        return []
    return [
        part
        for part in re.findall(r"[A-Za-zÀ-ÿ]+", full_name)
        if len(_normalize_for_match(part)) >= 3
    ]


def _scrub_text(value: str, cv: CVData, counts: dict[str, int]) -> str:
    """Scrub one non-technology text field deterministically."""
    value = _replace_pattern(value, _EMAIL_RE, _PLACEHOLDERS["email"], counts, "email")
    protected_dates, date_markers = _protect_dates(value)
    value = _restore_dates(_redact_phones(protected_dates, counts), date_markers)
    value = _replace_pattern(value, _URL_RE, _PLACEHOLDERS["url"], counts, "url")
    value = _replace_pattern(value, _DOB_RE, _PLACEHOLDERS["age"], counts, "age")
    value = _replace_pattern(value, _AGE_RE, _PLACEHOLDERS["age"], counts, "age")
    value = _replace_pattern(value, _GENDER_RE, _PLACEHOLDERS["gender"], counts, "gender")
    value = _replace_pattern(
        value, _NATIONALITY_RE, _PLACEHOLDERS["nationality"], counts, "nationality"
    )

    full_name = cv.contact.full_name
    if full_name:
        value, count = _replace_terms(value, [full_name], _PLACEHOLDERS["name"])
        if count:
            counts["name"] = counts.get("name", 0) + count

    contact_locations = [
        location
        for location in (cv.contact.location, cv.contact.address)
        if location and location.strip()
    ]
    value, count = _replace_terms(value, contact_locations, _PLACEHOLDERS["location"])
    if count:
        counts["location"] = counts.get("location", 0) + count

    protected_value, protected = _protect_terms(value, _technology_terms(cv))
    protected_value, count = _replace_terms(
        protected_value, _name_parts(full_name), _PLACEHOLDERS["name"]
    )
    if count:
        counts["name"] = counts.get("name", 0) + count
    return _restore_terms(protected_value, protected)


def _scrub_url_list(values: list[str], counts: dict[str, int]) -> list[str]:
    """Replace every URL in a structured link list without retaining its value."""
    result: list[str] = []
    for value in values:
        scrubbed = _replace_pattern(value, _URL_RE, _PLACEHOLDERS["url"], counts, "url")
        result.append(scrubbed)
    return result


def _report(counts: dict[str, int], cv: CVData) -> AnonymizationReport:
    """Build a report containing counts and no original values."""
    counts = dict(sorted((key, value) for key, value in counts.items() if value > 0))
    flags = {
        "age": cv.protected_metadata.age_or_dob_detected,
        "gender": cv.protected_metadata.gender_indicators_detected,
        "nationality": cv.protected_metadata.nationality_detected,
        "photo": cv.protected_metadata.has_photo,
    }
    for category, detected in flags.items():
        if detected and category not in counts:
            counts[category] = 1
    counts = dict(sorted(counts.items()))
    return AnonymizationReport(
        redacted_categories=list(counts),
        redaction_counts=counts,
        redaction_count=sum(counts.values()),
        passed=True,
        notes=[
            "Structured contact and protected metadata were removed before matching.",
            "Counts contain categories only; original values are never retained.",
        ],
    )


def _fingerprint(cv: AnonymizedCVData) -> str:
    """Hash only anonymized professional content for stable batch ordering."""
    payload = cv.model_dump(exclude={"candidate_id", "anonymization_report"}, mode="json")
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def anonymize_cv(cv: CVData) -> AnonymizedCVData:
    """Return a deterministic anonymized CV without invoking an LLM."""
    counts: dict[str, int] = {}

    contact_categories = (
        ("name", cv.contact.full_name),
        ("email", cv.contact.email),
        ("phone", cv.contact.phone),
        ("location", cv.contact.address),
        ("location", cv.contact.location),
    )
    for category, value in contact_categories:
        if value and value.strip():
            counts[category] = counts.get(category, 0) + 1
    if cv.contact.public_links:
        counts["url"] = counts.get("url", 0) + len(cv.contact.public_links)

    def scrub(value: str) -> str:
        return _scrub_text(value, cv, counts)

    experiences = [
        ExperienceItem(
            company=scrub(exp_item.company) if exp_item.company else None,
            role=scrub(exp_item.role),
            start_date=exp_item.start_date,
            end_date=exp_item.end_date,
            duration_months=exp_item.duration_months,
            description=scrub(exp_item.description),
            technologies=list(exp_item.technologies),
        )
        for exp_item in cv.experience
    ]
    education = [
        EducationItem(
            institution=scrub(edu_item.institution) if edu_item.institution else None,
            degree=scrub(edu_item.degree),
            field_of_study=scrub(edu_item.field_of_study) if edu_item.field_of_study else None,
            dates=edu_item.dates,
        )
        for edu_item in cv.education
    ]
    languages = [
        LanguageProficiency(
            language=scrub(language_item.language),
            level=scrub(language_item.level) if language_item.level else None,
        )
        for language_item in cv.languages
    ]
    certifications = [
        CertificationItem(
            name=scrub(cert_item.name),
            issuer=scrub(cert_item.issuer) if cert_item.issuer else None,
            date=cert_item.date,
        )
        for cert_item in cv.certifications
    ]
    projects = [
        ProjectItem(
            name=scrub(project_item.name),
            description=scrub(project_item.description),
            technologies=list(project_item.technologies),
            links=_scrub_url_list(project_item.links, counts),
        )
        for project_item in cv.projects
    ]
    injection_warnings = [scrub(warning) for warning in cv.injection_warnings]

    return AnonymizedCVData(
        candidate_id="Candidate-001",
        summary=scrub(cv.summary) if cv.summary else None,
        experience=experiences,
        education=education,
        technical_skills=list(cv.technical_skills),
        soft_skills=list(cv.soft_skills),
        languages=languages,
        certifications=certifications,
        projects=projects,
        detected_language=cv.detected_language,
        injection_warnings=injection_warnings,
        anonymization_report=_report(counts, cv),
    )


def assign_stable_candidate_ids(cvs: list[AnonymizedCVData]) -> list[AnonymizedCVData]:
    """Assign sequential IDs by anonymized fingerprint, independent of upload order."""
    ordered_indexes = sorted(range(len(cvs)), key=lambda index: _fingerprint(cvs[index]))
    identifiers = {
        index: f"Candidate-{position:03d}"
        for position, index in enumerate(ordered_indexes, start=1)
    }
    return [
        cv.model_copy(update={"candidate_id": identifiers[index]}) for index, cv in enumerate(cvs)
    ]


def anonymized_cv_to_text(cv: AnonymizedCVData) -> str:
    """Serialize only anonymized professional fields for quote verification and explanations."""
    parts: list[str] = []
    if cv.summary:
        parts.append(cv.summary)
    for exp_item in cv.experience:
        parts.extend(
            value
            for value in (
                exp_item.company,
                exp_item.role,
                exp_item.start_date,
                exp_item.end_date,
                exp_item.description,
                *exp_item.technologies,
            )
            if value
        )
    for edu_item in cv.education:
        parts.extend(
            value
            for value in (
                edu_item.institution,
                edu_item.degree,
                edu_item.field_of_study,
                edu_item.dates,
            )
            if value
        )
    parts.extend(cv.technical_skills)
    parts.extend(cv.soft_skills)
    for language_item in cv.languages:
        parts.extend(value for value in (language_item.language, language_item.level) if value)
    for cert_item in cv.certifications:
        parts.extend(value for value in (cert_item.name, cert_item.issuer) if value)
    for project_item in cv.projects:
        parts.extend(
            value
            for value in (
                project_item.name,
                project_item.description,
                *project_item.technologies,
            )
            if value
        )
    return "\n".join(parts)
