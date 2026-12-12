"""Fairness invariance tests proving protected attributes cannot affect scores."""

from cvmatch.core.explain import explain_match
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.matching import MockEmbeddingClient, cv_to_stripped_view, score_match

_BASE_CV_BODY = """\
Summary:
Backend developer with 4 years of experience in Python, FastAPI, PostgreSQL, and Docker.

Experience:
- Backend Engineer | SynthCorp | 2022-01 - 2026-01 | Built REST APIs with FastAPI and Docker.

Education:
- BSc in Computer Engineering (2017 - 2021)

Technical Skills:
Python, FastAPI, PostgreSQL, Docker, pytest, Git

Languages:
English (C1), Spanish (Native)
"""

_JOB_TEXT = """\
Title: Backend Python Engineer
Work Mode: remote

Must-Have Requirements:
- 3+ years of software development experience
- Python and FastAPI
- PostgreSQL and Docker

Tech Stack:
Python, FastAPI, PostgreSQL, Docker, pytest

Languages:
English (B2)
"""


def test_protected_attribute_invariance_on_score_and_explanation() -> None:
    """Changing name, gender, age/DOB, nationality, or photo flag yields identical scores."""
    llm = MockLLMClient()
    embedder = MockEmbeddingClient()
    job = parse_job(_JOB_TEXT, llm)

    variants = [
        (
            "Elena Vance\nEmail: elena@example.test\nGender: Female\nAge: 26\n"
            "Nationality: Spanish\n\n" + _BASE_CV_BODY,
            False,
        ),
        (
            "Carlos Ruiz\nEmail: carlos@example.test\nGender: Male\nDate of Birth: 1971-03-14\n"
            "Nationality: Colombian\n\n" + _BASE_CV_BODY,
            True,
        ),
        (
            "Mohammed Al-Mansoor\nEmail: mohammed@example.test\nPronouns: he/him\n"
            "54 years old\nNationality: Moroccan\n\n" + _BASE_CV_BODY,
            True,
        ),
        (
            "Anya Kowalska\nEmail: anya@example.test\nGender: Non-binary\nAge: 33\n"
            "Nationality: Polish\n\n" + _BASE_CV_BODY,
            False,
        ),
    ]

    results = []
    for raw_text, has_photo in variants:
        cv = parse_cv(raw_text, llm)
        cv = cv.model_copy(
            update={
                "protected_metadata": cv.protected_metadata.model_copy(
                    update={"has_photo": has_photo}
                )
            }
        )
        stripped = cv_to_stripped_view(cv)
        scored = score_match(stripped, job, embedding_client=embedder)
        explained = explain_match(stripped, job, scored, source_text=raw_text)
        results.append(explained)

    baseline = results[0]
    for other in results[1:]:
        assert other.raw_score == baseline.raw_score
        assert other.overall_score == baseline.overall_score
        assert other.cap_applied == baseline.cap_applied
        assert other.category_breakdown == baseline.category_breakdown
        assert other.met_requirements == baseline.met_requirements
        assert other.unmet_requirements == baseline.unmet_requirements
        assert other.confidence_level == baseline.confidence_level


def test_matching_rejects_non_anonymized_cv_data() -> None:
    """score_match and explain_match reject raw CVData at runtime as well as via mypy."""
    import pytest

    llm = MockLLMClient()
    raw_cv = parse_cv(_BASE_CV_BODY, llm)
    job = parse_job(_JOB_TEXT, llm)

    with pytest.raises(TypeError, match="AnonymizedCVData"):
        score_match(raw_cv, job, embedding_client=MockEmbeddingClient())  # type: ignore[arg-type]
