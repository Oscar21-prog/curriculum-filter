"""Unit tests for parse_cv() and parse_job() structured extraction."""

from pathlib import Path

import pytest

from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import LLMValidationError, MockLLMClient
from cvmatch.core.models import CVData, JobData
from cvmatch.core.parsing import EmptyDocumentError, parse_document

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def test_parse_cv_on_synthetic_resumes_en_and_es() -> None:
    """parse_cv extracts isolated contact info, language, and leaves absent fields empty."""
    llm = MockLLMClient()

    en_txt = parse_document(
        (SYNTHETIC_DIR / "resumes" / "cv_en_backend_strong.txt").read_bytes(),
        "cv_en_backend_strong.txt",
    )
    cv_en = parse_cv(en_txt, llm)
    assert isinstance(cv_en, CVData)
    assert cv_en.contact.full_name == "Jordan Vance"
    assert cv_en.contact.email == "jordan.vance@example.test"
    assert cv_en.detected_language == "en"
    assert "FastAPI" in cv_en.technical_skills
    assert len(cv_en.experience) == 2
    assert cv_en.certifications == []

    es_txt = parse_document(
        (SYNTHETIC_DIR / "resumes" / "cv_es_backend_mid.txt").read_bytes(),
        "cv_es_backend_mid.txt",
    )
    cv_es = parse_cv(es_txt, llm)
    assert cv_es.contact.full_name == "Lucia Mendoza"
    assert cv_es.detected_language == "es"
    assert len(cv_es.certifications) == 1
    assert cv_es.projects == []

    en_docx = parse_document(
        (SYNTHETIC_DIR / "resumes" / "cv_en_junior_data.docx").read_bytes(),
        "cv_en_junior_data.docx",
    )
    cv_docx = parse_cv(en_docx, llm)
    assert cv_docx.contact.full_name == "Samira Patel"
    assert cv_docx.detected_language == "en"
    assert cv_docx.contact.address is None
    assert len(cv_docx.projects) == 1

    es_pdf = parse_document(
        (SYNTHETIC_DIR / "resumes" / "cv_es_fullstack_gaps.pdf").read_bytes(),
        "cv_es_fullstack_gaps.pdf",
    )
    cv_pdf = parse_cv(es_pdf, llm)
    assert cv_pdf.contact.full_name == "Mateo Navarro"
    assert cv_pdf.detected_language == "es"
    assert cv_pdf.projects == []


def test_parse_job_on_synthetic_posting() -> None:
    """parse_job extracts structured mandatory, preferred, and stack fields."""
    llm = MockLLMClient()
    job_doc = parse_document(
        (SYNTHETIC_DIR / "jobs" / "job_backend_python.txt").read_bytes(),
        "job_backend_python.txt",
    )
    job = parse_job(job_doc, llm)
    assert isinstance(job, JobData)
    assert job.title == "Backend Python Engineer"
    assert job.company == "VegaAnalytics (Synthetic)"
    assert job.min_years_experience == 3.0
    assert job.work_mode == "hybrid"
    assert job.detected_language == "en"
    assert len(job.must_have_requirements) == 4
    assert len(job.nice_to_have_requirements) == 2
    assert "FastAPI" in job.tech_stack


def test_extraction_retries_and_empty_error() -> None:
    """Invalid JSON retries deterministically and persistent failure raises LLMValidationError."""
    valid_cv = CVData(summary="Valid summary", technical_skills=["Python"]).model_dump_json()
    retrying_llm = MockLLMClient(
        max_retries=1,
        scripted_raw_outputs=["{invalid-json", valid_cv],
    )
    cv = parse_cv("Python developer", retrying_llm)
    assert cv.summary == "Valid summary"

    failing_llm = MockLLMClient(
        max_retries=1,
        scripted_raw_outputs=["not-json", '{"unexpected_key": 123}'],
    )
    with pytest.raises(LLMValidationError):
        parse_cv("Python developer", failing_llm)

    with pytest.raises(EmptyDocumentError):
        parse_cv("   ", MockLLMClient())

    with pytest.raises(EmptyDocumentError):
        parse_job("   ", MockLLMClient())
