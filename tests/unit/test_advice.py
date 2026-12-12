"""Unit tests for grounded Candidate-mode advice."""

from pathlib import Path

from cvmatch.core.advice import generate_candidate_advice
from cvmatch.core.explain import explain_match
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.matching import MockEmbeddingClient, cv_to_stripped_view, score_match
from cvmatch.core.models import CandidateAdvice, CVData, JobData
from cvmatch.core.parsing import parse_document

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _candidate_result() -> tuple[object, object, object, str]:
    """Build one fully offline candidate result from synthetic fixtures."""
    llm = MockLLMClient()
    resume_path = SYNTHETIC_DIR / "resumes" / "cv_en_backend_strong.txt"
    job_path = SYNTHETIC_DIR / "jobs" / "job_es_fullstack.txt"
    resume_doc = parse_document(resume_path.read_bytes(), resume_path.name)
    job_doc = parse_document(job_path.read_bytes(), job_path.name)
    cv = parse_cv(resume_doc, llm)
    job = parse_job(job_doc, llm)
    stripped = cv_to_stripped_view(cv)
    scored = score_match(
        stripped,
        job,
        embedding_client=MockEmbeddingClient(),
        evaluate_location=False,
        prefer_cv_language=True,
    )
    explained = explain_match(
        stripped,
        job,
        scored,
        source_text=resume_doc.text,
        prefer_cv_language=True,
        llm_client=llm,
    )
    return cv, job, explained, resume_doc.text


def test_candidate_advice_is_grounded_and_follows_requested_language() -> None:
    """Advice reports missing skills without claiming unsupported experience."""
    cv, job, match_result, source_text = _candidate_result()
    advice = generate_candidate_advice(
        cv,
        job,
        match_result,
        source_text=source_text,
        output_language="es",
        location_evaluated=False,
    )

    assert isinstance(advice, CandidateAdvice)
    assert advice.output_language == "es"
    assert advice.location_note is not None
    assert "Ubicación no evaluada" in advice.location_note
    assert advice.missing_keywords
    assert all(
        keyword.casefold() not in source_text.casefold() for keyword in advice.missing_keywords
    )
    assert advice.disclaimer.startswith("Este consejo")
    assert any(item.section == "skills" for item in advice.rewrite_suggestions)
    assert all(item.suggested_change for item in advice.rewrite_suggestions)


def test_candidate_location_is_not_scored_as_neutral_fifty() -> None:
    """Onsite/hybrid candidate scoring exposes location as not evaluated."""
    _cv, _job, match_result, _source_text = _candidate_result()
    category = next(
        item
        for item in match_result.category_breakdown
        if item.category == "languages_location_mode"
    )
    assert category.raw_score != 50.0
    assert any("location not evaluated" in warning.casefold() for warning in match_result.warnings)


def test_missing_keywords_keep_ci_cd_as_one_token() -> None:
    """Compound CI/CD terminology is reported as one missing keyword."""
    cv = CVData(detected_language="en")
    job = JobData(title="Platform Engineer", tech_stack=["CI/CD"])
    match_result = score_match(
        cv_to_stripped_view(cv),
        job,
        embedding_client=MockEmbeddingClient(),
    )

    advice = generate_candidate_advice(
        cv,
        job,
        match_result,
        source_text="Platform Engineer",
        output_language="en",
    )

    assert advice.missing_keywords == ["CI/CD"]
