"""Integration tests for Recruiter mode with deterministic mock providers."""

import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cvmatch.api.app import create_app
from cvmatch.config import HUMAN_DECISION_NOTICE, Settings
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.llm.base import LLMClient, ModelT
from cvmatch.core.matching.embeddings import EmbeddingClient, MockEmbeddingClient

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _client(**overrides: object) -> TestClient:
    """Create a recruiter API client with mock providers and no .env loading."""
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="mock",
        **overrides,
    )
    return TestClient(create_app(settings))


def _resume_file(filename: str) -> tuple[str, bytes, str]:
    """Return a multipart tuple for a synthetic resume."""
    path = SYNTHETIC_DIR / "resumes" / filename
    return filename, path.read_bytes(), "text/plain"


def _job_file(filename: str = "job_backend_python.txt") -> tuple[str, bytes, str]:
    """Return a multipart tuple for a synthetic job posting."""
    path = SYNTHETIC_DIR / "jobs" / filename
    return filename, path.read_bytes(), "text/plain"


def _batch_files(*filenames: str) -> list[tuple[str, tuple[str, bytes, str]]]:
    """Build repeated multipart `resumes` fields."""
    return [("resumes", _resume_file(filename)) for filename in filenames]


def test_recruiter_api_returns_anonymous_explained_ranking() -> None:
    """Valid synthetic resumes are ranked without returning identifying filenames."""
    files = [*_batch_files("cv_en_backend_strong.txt", "cv_es_fullstack_gaps.pdf")]
    files.append(("job_file", _job_file()))
    response = _client().post(
        "/recruiter/rank",
        files=files,
        data={"output_language": "en"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["human_decision_notice"] == HUMAN_DECISION_NOTICE
    assert payload["errors"] == []
    assert len(payload["ranked_candidates"]) == 2
    assert [item["rank"] for item in payload["ranked_candidates"]] == [1, 2]
    assert all(
        item["candidate_id"].startswith("Candidate-") for item in payload["ranked_candidates"]
    )
    assert all("filename" not in item for item in payload["ranked_candidates"])
    assert all(item["match_result"]["evidence"] for item in payload["ranked_candidates"])
    assert all(item["anonymization_report"]["passed"] for item in payload["ranked_candidates"])


@pytest.mark.parametrize(
    ("filename", "content", "code"),
    [
        ("empty.txt", b"", "empty_document"),
        ("unsupported.exe", b"synthetic", "unsupported_file_type"),
        ("broken.docx", b"not a docx archive", "corrupted_document"),
    ],
)
def test_recruiter_api_reports_bad_files_without_aborting_batch(
    filename: str,
    content: bytes,
    code: str,
) -> None:
    """A bad resume appears in errors while a valid resume remains ranked."""
    files: list[tuple[str, Any]] = [
        ("resumes", _resume_file("cv_en_backend_strong.txt")),
        ("resumes", (filename, content, "application/octet-stream")),
    ]
    response = _client().post(
        "/recruiter/rank",
        files=[*files, ("job_file", _job_file())],
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["ranked_candidates"]) == 1
    assert any(
        error["filename"] == filename and error["code"] == code for error in payload["errors"]
    )
    assert payload["human_decision_notice"] == HUMAN_DECISION_NOTICE


def test_recruiter_api_partial_batch_keeps_ranking_order_with_fake_pdf_and_docx() -> None:
    """Fake PDF and DOCX files become errors while valid ranking order is unchanged."""
    valid_files = _batch_files("cv_en_backend_strong.txt", "cv_es_fullstack_gaps.pdf")
    valid_response = _client().post(
        "/recruiter/rank",
        files=[*valid_files, ("job_file", _job_file())],
    )
    mixed_response = _client().post(
        "/recruiter/rank",
        files=[
            *valid_files,
            ("resumes", ("fake.pdf", b"not a pdf", "application/pdf")),
            ("resumes", ("fake.docx", b"not a docx", "application/vnd.openxmlformats")),
            ("job_file", _job_file()),
        ],
    )

    assert valid_response.status_code == 200
    assert mixed_response.status_code == 200
    valid_payload = valid_response.json()
    mixed_payload = mixed_response.json()
    assert [
        (item["candidate_id"], item["rank"]) for item in valid_payload["ranked_candidates"]
    ] == [(item["candidate_id"], item["rank"]) for item in mixed_payload["ranked_candidates"]]
    assert mixed_payload["human_decision_notice"] == HUMAN_DECISION_NOTICE
    assert {error["filename"]: error["code"] for error in mixed_payload["errors"]} == {
        "fake.pdf": "corrupted_document",
        "fake.docx": "corrupted_document",
    }


def test_recruiter_api_returns_structured_error_for_corrupt_job() -> None:
    """An invalid job fails the request with errors and the human-decision notice."""
    response = _client().post(
        "/recruiter/rank",
        files=[
            ("resumes", _resume_file("cv_en_backend_strong.txt")),
            ("job_file", ("broken.pdf", b"not a pdf", "application/pdf")),
        ],
    )

    assert response.status_code == 422
    payload = response.json()
    assert payload["errors"][0]["filename"] == "broken.pdf"
    assert payload["errors"][0]["code"] == "corrupted_document"
    assert payload["human_decision_notice"] == HUMAN_DECISION_NOTICE


def test_recruiter_api_returns_structured_error_when_no_resume_is_valid() -> None:
    """An all-failed resume batch returns 422 without exposing document content."""
    response = _client().post(
        "/recruiter/rank",
        files=[
            ("resumes", ("fake.pdf", b"not a pdf", "application/pdf")),
            ("resumes", ("fake.docx", b"not a docx", "application/vnd.openxmlformats")),
        ],
        data={"job_text": "Title: Synthetic role"},
    )

    assert response.status_code == 422
    payload = response.json()
    assert {error["code"] for error in payload["errors"]} == {"corrupted_document"}
    assert payload["human_decision_notice"] == HUMAN_DECISION_NOTICE
    assert all("not a pdf" not in str(error) for error in payload["errors"])


def test_recruiter_api_enforces_count_and_total_size_limits() -> None:
    """Batch limits reject excess resumes and stop reading after total bytes are exceeded."""
    too_many = _client(max_recruiter_resumes=1).post(
        "/recruiter/rank",
        files=[
            *_batch_files("cv_en_backend_strong.txt", "cv_en_backend_strong.txt"),
            ("job_file", _job_file()),
        ],
    )
    assert too_many.status_code == 413
    assert too_many.json()["detail"]["code"] == "too_many_resumes"
    assert too_many.json()["human_decision_notice"] == HUMAN_DECISION_NOTICE

    total_limited = _client(max_recruiter_total_size_mb=1).post(
        "/recruiter/rank",
        files=[
            ("resumes", ("one.txt", b"Summary: Small synthetic resume", "text/plain")),
            ("resumes", ("two.txt", b"B" * 1_100_000, "text/plain")),
        ],
        data={"job_text": "Title: Synthetic role"},
    )
    assert total_limited.status_code == 200
    assert any(error["code"] == "total_size_too_large" for error in total_limited.json()["errors"])


def test_recruiter_api_rejects_missing_or_conflicting_job_input() -> None:
    """Batch-level job input validation is explicit."""
    client = _client()
    files = _batch_files("cv_en_backend_strong.txt")
    missing = client.post("/recruiter/rank", files=files)
    conflicting = client.post(
        "/recruiter/rank",
        files=[*files, ("job_file", _job_file())],
        data={"job_text": "Title: Synthetic role"},
    )

    assert missing.status_code == 400
    assert missing.json()["detail"]["code"] == "missing_job_input"
    assert missing.json()["human_decision_notice"] == HUMAN_DECISION_NOTICE
    assert conflicting.status_code == 400
    assert conflicting.json()["detail"]["code"] == "conflicting_job_inputs"
    assert conflicting.json()["human_decision_notice"] == HUMAN_DECISION_NOTICE


class _SpyLLM(LLMClient):
    """Spy that delegates to the offline mock while recording payload boundaries."""

    def __init__(self) -> None:
        self.delegate = MockLLMClient()
        self.payloads: list[tuple[str, str]] = []

    @property
    def provider_name(self) -> str:
        return "spy"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_data: str,
        response_model: type[ModelT],
    ) -> ModelT:
        self.payloads.append(("structured", user_data))
        return self.delegate.generate_structured(
            system_prompt=system_prompt,
            user_data=user_data,
            response_model=response_model,
        )

    def generate_text(self, *, system_prompt: str, user_data: str) -> str:
        self.payloads.append(("text", user_data))
        return self.delegate.generate_text(system_prompt=system_prompt, user_data=user_data)


class _SpyEmbedding(EmbeddingClient):
    """Spy that delegates vector generation to the offline mock."""

    def __init__(self) -> None:
        self.delegate = MockEmbeddingClient()
        self.texts: list[str] = []

    @property
    def provider_name(self) -> str:
        return "spy"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return self.delegate.embed_texts(texts)


def test_recruiter_api_never_sends_pii_after_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spy providers see raw PII only during extraction, never in recruiter analysis."""
    import cvmatch.api.routers.recruiter as recruiter_router

    spy_llm = _SpyLLM()
    spy_embedding = _SpyEmbedding()
    score_inputs: list[str] = []
    explain_inputs: list[str] = []
    original_score = recruiter_router.score_match
    original_explain = recruiter_router.explain_match

    def score_spy(cv: Any, job: Any, **kwargs: Any) -> Any:
        score_inputs.append(cv.model_dump_json())
        return original_score(cv, job, **kwargs)

    def explain_spy(cv: Any, job: Any, result: Any, **kwargs: Any) -> Any:
        explain_inputs.append(kwargs["source_text"])
        return original_explain(cv, job, result, **kwargs)

    monkeypatch.setattr(recruiter_router, "create_llm_client", lambda settings: spy_llm)
    monkeypatch.setattr(recruiter_router, "create_embedding_client", lambda settings: spy_embedding)
    monkeypatch.setattr(recruiter_router, "score_match", score_spy)
    monkeypatch.setattr(recruiter_router, "explain_match", explain_spy)

    raw_resume = (
        "Ana Example\n"
        "Email: ana@example.test\n"
        "Phone: +34 600 123 456\n"
        "Location: Madrid\n"
        "Summary:\n"
        "Backend developer with Python and FastAPI experience.\n"
        "Technical Skills:\n"
        "Python, FastAPI\n"
    )
    response = _client().post(
        "/recruiter/rank",
        files=[("resumes", ("synthetic.txt", raw_resume.encode(), "text/plain"))],
        data={"job_text": "Title: Backend Engineer\nTech Stack:\nPython, FastAPI"},
    )

    assert response.status_code == 200
    sensitive_values = ("ana@example.test", "+34 600 123 456", "Ana Example", "Madrid")
    assert any(
        kind == "structured" and sensitive_values[0] in value for kind, value in spy_llm.payloads
    )
    assert all(
        not any(secret.casefold() in value.casefold() for secret in sensitive_values)
        for kind, value in spy_llm.payloads
        if kind == "text"
    )
    assert all(
        not any(secret.casefold() in value.casefold() for secret in sensitive_values)
        for value in [*score_inputs, *explain_inputs, *spy_embedding.texts]
    )


def test_recruiter_api_keeps_uploads_in_memory_and_out_of_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed recruiter request creates no files and does not log resume text."""
    monkeypatch.chdir(tmp_path)
    sentinel = "UNIQUE_RECRUITER_PRIVACY_SENTINEL"
    raw_resume = f"Summary:\nBackend engineer {sentinel}\nTechnical Skills:\nPython\n"
    with caplog.at_level(logging.DEBUG):
        response = _client().post(
            "/recruiter/rank",
            files=[("resumes", ("resume.txt", raw_resume.encode(), "text/plain"))],
            data={"job_text": "Title: Synthetic role"},
        )

    assert response.status_code == 200
    assert list(tmp_path.rglob("*")) == []
    assert all(sentinel not in record.getMessage() for record in caplog.records)
