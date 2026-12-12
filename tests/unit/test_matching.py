"""Unit tests for scoring categories, must-have cap, synonym normalization, and embeddings."""

from pathlib import Path

import pytest

from cvmatch.config import CATEGORY_WEIGHTS
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.matching import (
    MockEmbeddingClient,
    SentenceTransformersEmbeddingClient,
    cosine_similarity,
    cv_to_stripped_view,
    normalize_skill_name,
    score_match,
)
from cvmatch.core.models import (
    AnonymizationReport,
    AnonymizedCVData,
    EducationItem,
    ExperienceItem,
    JobData,
    LanguageProficiency,
    LanguageRequirement,
)
from cvmatch.core.parsing import parse_document

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _anon_cv(**kwargs: object) -> AnonymizedCVData:
    defaults: dict[str, object] = {
        "candidate_id": "Candidate-001",
        "anonymization_report": AnonymizationReport(passed=True),
    }
    defaults.update(kwargs)
    return AnonymizedCVData(**defaults)  # type: ignore[arg-type]


def test_synonym_and_casing_normalization() -> None:
    """Synonyms and punctuation variations map to identical canonical skill keys."""
    assert normalize_skill_name("JS") == normalize_skill_name("JavaScript") == "javascript"
    assert normalize_skill_name("Postgres") == normalize_skill_name("PostgreSQL") == "postgresql"
    assert normalize_skill_name("k8s") == normalize_skill_name("Kubernetes") == "kubernetes"
    assert normalize_skill_name("Python 3.11+") == normalize_skill_name("py") == "python"
    assert normalize_skill_name("CI/CD") == normalize_skill_name("GitHub Actions") == "cicd"

    cv = _anon_cv(technical_skills=["py", "JS", "Postgres", "K8s", "GitHub Actions"])
    job = JobData(
        title="Platform Engineer",
        must_have_requirements=["Python", "PostgreSQL"],
        tech_stack=["Python", "JavaScript", "PostgreSQL", "Kubernetes", "CI/CD"],
    )
    result = score_match(cv, job, embedding_client=MockEmbeddingClient())
    skills_cat = next(c for c in result.category_breakdown if c.category == "technical_skills")
    assert skills_cat.raw_score == 100.0
    assert result.cap_applied is False


def test_categories_and_edge_cases_in_isolation() -> None:
    """Edge cases (empty CV, missing job fields) never crash and keep valid weight sums."""
    empty_cv = _anon_cv()
    minimal_job = JobData(title="Generalist")

    res_empty = score_match(empty_cv, minimal_job, embedding_client=MockEmbeddingClient())
    assert abs(sum(c.weight for c in res_empty.category_breakdown) - 100.0) < 1e-6
    assert 0.0 <= res_empty.overall_score <= 100.0
    assert res_empty.confidence_level == "low"

    # Empty skills and no experience against strict job
    strict_job = JobData(
        title="Senior Backend",
        must_have_requirements=["5+ years experience", "Bachelor degree", "Python"],
        tech_stack=["Python", "Docker"],
        min_years_experience=5.0,
        languages=[LanguageRequirement(language="English", level="C1", mandatory=True)],
        nice_to_have_requirements=["Redis"],
        work_mode="onsite",
    )
    res_strict = score_match(empty_cv, strict_job, embedding_client=MockEmbeddingClient())
    assert res_strict.cap_applied is True
    assert res_strict.overall_score <= 60.0
    by_name = {c.category: c for c in res_strict.category_breakdown}
    assert by_name["mandatory_rules"].raw_score == 0.0
    assert by_name["technical_skills"].raw_score == 0.0
    assert by_name["semantic_relevance"].raw_score == 0.0
    assert by_name["experience_alignment"].raw_score == 0.0
    assert by_name["nice_to_have"].raw_score == 0.0
    assert abs(sum(c.weight for c in res_strict.category_breakdown) - 100.0) < 1e-6
    assert res_strict.raw_score <= 60.0
    assert any("Cap triggered but not binding" in warning for warning in res_strict.warnings)
    assert not any("Score capped at" in warning for warning in res_strict.warnings)
    for cat, expected_weight in CATEGORY_WEIGHTS.items():
        assert by_name[cat].weight == expected_weight


def test_must_have_cap_transparency_and_configurable_threshold() -> None:
    """Missing mandatory requirement caps overall_score while preserving raw_score and trigger."""
    cv = _anon_cv(
        summary="Experienced backend engineer building Python FastAPI microservices and SQL APIs.",
        experience=[
            ExperienceItem(
                role="Senior Python Engineer",
                start_date="2020-01",
                end_date="2026-01",
                description="Built Python, FastAPI, PostgreSQL, and Docker systems.",
                technologies=["Python", "FastAPI", "PostgreSQL", "Docker"],
            )
        ],
        education=[EducationItem(degree="BSc Computer Science")],
        technical_skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Git", "pytest"],
        languages=[LanguageProficiency(language="English", level="Native")],
    )
    job = JobData(
        title="Backend Engineer",
        must_have_requirements=[
            "Python and FastAPI",
            "Kubernetes production deployment",  # intentionally missing
        ],
        tech_stack=["Python", "FastAPI", "PostgreSQL", "Docker"],
        min_years_experience=3.0,
        work_mode="remote",
    )

    capped_default = score_match(cv, job, embedding_client=MockEmbeddingClient())
    assert capped_default.raw_score > 60.0
    assert capped_default.cap_applied is True
    assert capped_default.cap_value == 60.0
    assert capped_default.overall_score == 60.0
    assert capped_default.capped_by_requirements == ["Kubernetes production deployment"]
    assert any("capped at 60.0/100" in w for w in capped_default.warnings)

    capped_custom = score_match(
        cv,
        job,
        embedding_client=MockEmbeddingClient(),
        must_have_score_cap=45.0,
    )
    assert capped_custom.raw_score == capped_default.raw_score
    assert capped_custom.cap_value == 45.0
    assert capped_custom.overall_score == 45.0


def test_synthetic_resumes_and_jobs_differentiate_fit() -> None:
    """Synthetic CVs rank coherently across the 3 synthetic jobs (high/medium/low fit)."""
    llm = MockLLMClient()
    embedder = MockEmbeddingClient()

    def load_cv(filename: str) -> AnonymizedCVData:
        doc = parse_document((SYNTHETIC_DIR / "resumes" / filename).read_bytes(), filename)
        return cv_to_stripped_view(parse_cv(doc, llm))

    def load_job(filename: str) -> JobData:
        doc = parse_document((SYNTHETIC_DIR / "jobs" / filename).read_bytes(), filename)
        return parse_job(doc, llm)

    cv_strong_en = load_cv("cv_en_backend_strong.txt")
    cv_mid_es = load_cv("cv_es_backend_mid.txt")
    cv_junior_data = load_cv("cv_en_junior_data.docx")
    cv_gaps_es = load_cv("cv_es_fullstack_gaps.pdf")

    job_backend = load_job("job_backend_python.txt")
    job_data = load_job("job_data_analyst_python.txt")
    job_fullstack_es = load_job("job_es_fullstack.txt")

    res_strong = score_match(cv_strong_en, job_backend, embedding_client=embedder)
    res_mid = score_match(cv_mid_es, job_backend, embedding_client=embedder)
    res_junior_on_backend = score_match(cv_junior_data, job_backend, embedding_client=embedder)
    assert res_strong.cap_applied is False
    assert res_strong.overall_score > res_mid.overall_score > res_junior_on_backend.overall_score
    assert res_junior_on_backend.cap_applied is True

    # Junior data CV is a high, uncapped fit on the Data Analyst role
    res_junior_on_data = score_match(cv_junior_data, job_data, embedding_client=embedder)
    assert res_junior_on_data.cap_applied is False
    assert res_junior_on_data.overall_score >= 70.0

    # Spanish fullstack CV matches Spanish fullstack job cleanly (no cap)
    res_gaps_on_es = score_match(cv_gaps_es, job_fullstack_es, embedding_client=embedder)
    assert res_gaps_es_score_ok(res_gaps_on_es.cap_applied, res_gaps_on_es.overall_score)


def res_gaps_es_score_ok(cap_applied: bool, overall_score: float) -> bool:
    return (not cap_applied) and overall_score >= 65.0


def test_mock_embedding_similarity_and_lazy_st_client() -> None:
    """MockEmbeddingClient gives higher similarity to related text; ST client is lazy."""
    embedder = MockEmbeddingClient()
    vecs = embedder.embed_texts(
        [
            "Python FastAPI PostgreSQL backend engineer",
            "Ingeniero backend Python FastAPI bases de datos",
            "Pastry chef sourdough bakery culinary arts",
        ]
    )
    sim_related = cosine_similarity(vecs[0], vecs[1])
    sim_unrelated = cosine_similarity(vecs[0], vecs[2])
    assert sim_related > sim_unrelated

    st_client = SentenceTransformersEmbeddingClient()
    assert st_client.provider_name == "sentence-transformers"
    assert st_client._model is None


@pytest.mark.slow
def test_real_sentence_transformers_embedding_opt_in() -> None:
    """Opt-in integration check for real multilingual SentenceTransformer embeddings."""
    client = SentenceTransformersEmbeddingClient()
    vecs = client.embed_texts(
        [
            "Backend Python developer with FastAPI",
            "Desarrollador backend Python con FastAPI",
        ]
    )
    assert len(vecs) == 2
    assert cosine_similarity(vecs[0], vecs[1]) > 0.7
