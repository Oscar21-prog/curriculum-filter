"""Unit tests for explain_match() quote verification and output language resolution."""

from pathlib import Path

from cvmatch.core.explain import explain_match, is_verifiable_quote
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.matching import MockEmbeddingClient, cv_to_stripped_view, score_match
from cvmatch.core.models import EvidenceSnippet
from cvmatch.core.parsing import parse_document

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def test_explain_match_verifies_quotes_and_respects_output_language() -> None:
    """Evidence quotes are verified substrings and output_language switches ES/EN cleanly."""
    llm = MockLLMClient()
    embedder = MockEmbeddingClient()

    cv_bytes = (SYNTHETIC_DIR / "resumes" / "cv_en_backend_strong.txt").read_bytes()
    cv_doc = parse_document(cv_bytes, "cv_en_backend_strong.txt")
    cv = cv_to_stripped_view(parse_cv(cv_doc, llm))

    job_es_bytes = (SYNTHETIC_DIR / "jobs" / "job_es_fullstack.txt").read_bytes()
    job_es_doc = parse_document(job_es_bytes, "job_es_fullstack.txt")
    job_es = parse_job(job_es_doc, llm)

    scored = score_match(cv, job_es, embedding_client=embedder)

    # auto follows job language (es) in recruiter/default mode
    explained_auto = explain_match(
        cv,
        job_es,
        scored,
        source_text=cv_doc.text,
        output_language="auto",
    )
    assert explained_auto.output_language == "es"
    assert "Evaluación para" in explained_auto.explanation
    assert len(explained_auto.evidence) >= 1
    for snippet in explained_auto.evidence:
        assert is_verifiable_quote(snippet.quote, cv_doc.text)

    # Explicit override to English
    explained_en = explain_match(
        cv,
        job_es,
        scored,
        source_text=cv_doc.text,
        output_language="en",
    )
    assert explained_en.output_language == "en"
    assert "Assessment for" in explained_en.explanation

    # Candidate preference (auto follows CV language -> en)
    explained_cand = explain_match(
        cv,
        job_es,
        scored,
        source_text=cv_doc.text,
        output_language="auto",
        prefer_cv_language=True,
    )
    assert explained_cand.output_language == "en"


def test_explain_match_drops_unverifiable_quotes() -> None:
    """Quotes not present as substrings of source_text are rejected/dropped."""
    llm = MockLLMClient()
    embedder = MockEmbeddingClient()

    cv_text = "Summary:\nPython developer.\n\nTechnical Skills:\nPython, SQL\n"
    cv = cv_to_stripped_view(parse_cv(cv_text, llm))
    job = parse_job("Title: Backend Dev\nMust-Have:\n- Python\nTech Stack:\nPython", llm)

    scored = score_match(cv, job, embedding_client=embedder)
    polluted = scored.model_copy(
        update={
            "evidence": [
                *scored.evidence,
                EvidenceSnippet(
                    source_section="experience",
                    quote="Led 50-person Kubernetes platform migration at HyperCorp",
                    supports_requirement="Kubernetes",
                ),
            ]
        }
    )

    cleaned = explain_match(cv, job, polluted, source_text=cv_text)
    quotes = [ev.quote for ev in cleaned.evidence]
    assert "Led 50-person Kubernetes platform migration at HyperCorp" not in quotes
    assert any("unverified evidence snippet" in w for w in cleaned.warnings)

    # If source_text omits all quotes, met_requirements cannot stay backed without evidence
    demoted = explain_match(cv, job, polluted, source_text="Unrelated text only")
    assert demoted.evidence == []
    assert demoted.met_requirements == []
    assert all(req.status == "uncertain" for req in demoted.unmet_requirements)
