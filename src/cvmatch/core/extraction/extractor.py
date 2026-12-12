"""Structured extraction functions for resumes and job postings."""

from cvmatch.core.extraction.prompts import (
    CV_EXTRACTION_SYSTEM_PROMPT,
    JOB_EXTRACTION_SYSTEM_PROMPT,
)
from cvmatch.core.llm.base import LLMClient
from cvmatch.core.models import CVData, JobData, ProtectedMetadata
from cvmatch.core.parsing import EmptyDocumentError, ParsedDocument
from cvmatch.core.parsing.signals import (
    detect_injection_warnings,
    detect_language,
    detect_protected_metadata,
)


class ExtractionError(Exception):
    """Raised when structured extraction cannot proceed on the provided input."""


def _unpack_source(source: str | ParsedDocument) -> tuple[str, bool]:
    """Extract normalized text and photo flag from string or ParsedDocument."""
    if isinstance(source, ParsedDocument):
        return source.text, source.has_photo
    cleaned = source.strip()
    if not cleaned:
        raise EmptyDocumentError("Cannot extract data from empty text.")
    return cleaned, False


def _merge_warnings(primary: list[str], deterministic: list[str]) -> list[str]:
    """Merge deterministic and LLM-reported warnings without duplicates."""
    seen: set[str] = set()
    merged: list[str] = []
    for item in [*primary, *deterministic]:
        normalized = item.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            merged.append(normalized)
    return merged


def parse_cv(source: str | ParsedDocument, llm_client: LLMClient) -> CVData:
    """Extract a validated CVData object from parsed resume text using LLMClient.

    Resume text is always wrapped as untrusted data and never persisted to disk.
    """
    text, has_photo = _unpack_source(source)
    extracted = llm_client.generate_structured(
        system_prompt=CV_EXTRACTION_SYSTEM_PROMPT,
        user_data=text,
        response_model=CVData,
    )

    det_warnings = detect_injection_warnings(text)
    det_protected = detect_protected_metadata(text, has_photo=has_photo)
    merged_protected = ProtectedMetadata(
        age_or_dob_detected=(
            extracted.protected_metadata.age_or_dob_detected or det_protected.age_or_dob_detected
        ),
        gender_indicators_detected=(
            extracted.protected_metadata.gender_indicators_detected
            or det_protected.gender_indicators_detected
        ),
        nationality_detected=(
            extracted.protected_metadata.nationality_detected or det_protected.nationality_detected
        ),
        has_photo=extracted.protected_metadata.has_photo or det_protected.has_photo,
    )
    detected_lang = (
        extracted.detected_language
        if extracted.detected_language != "unknown"
        else detect_language(text)
    )

    return extracted.model_copy(
        update={
            "protected_metadata": merged_protected,
            "detected_language": detected_lang,
            "injection_warnings": _merge_warnings(extracted.injection_warnings, det_warnings),
        }
    )


def parse_job(source: str | ParsedDocument, llm_client: LLMClient) -> JobData:
    """Extract a validated JobData object from parsed job posting text using LLMClient."""
    text, _ = _unpack_source(source)
    extracted = llm_client.generate_structured(
        system_prompt=JOB_EXTRACTION_SYSTEM_PROMPT,
        user_data=text,
        response_model=JobData,
    )

    det_warnings = detect_injection_warnings(text)
    detected_lang = (
        extracted.detected_language
        if extracted.detected_language != "unknown"
        else detect_language(text)
    )

    return extracted.model_copy(
        update={
            "detected_language": detected_lang,
            "injection_warnings": _merge_warnings(extracted.injection_warnings, det_warnings),
        }
    )
