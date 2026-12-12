"""Integration tests for the Candidate API with mock providers only."""

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cvmatch.api.app import create_app
from cvmatch.config import Settings
from cvmatch.core.parsing import EncryptedDocumentError

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _client(**overrides: object) -> TestClient:
    """Create an API client with deterministic providers and no .env loading."""
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="mock",
        **overrides,
    )
    return TestClient(create_app(settings))


def _resume_file(filename: str = "cv_en_backend_strong.txt") -> tuple[str, bytes, str]:
    """Return a multipart tuple for one synthetic resume."""
    path = SYNTHETIC_DIR / "resumes" / filename
    return filename, path.read_bytes(), "text/plain"


def _job_file(filename: str = "job_backend_python.txt") -> tuple[str, bytes, str]:
    """Return a multipart tuple for one synthetic job posting."""
    path = SYNTHETIC_DIR / "jobs" / filename
    return filename, path.read_bytes(), "text/plain"


def test_candidate_api_happy_path_returns_score_and_advice() -> None:
    """Candidate endpoint runs parse, score, explain, and advice end to end."""
    response = _client().post(
        "/candidate/analyze",
        files={"resume": _resume_file(), "job_file": _job_file()},
        data={"output_language": "en"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["job_input"] == "file"
    assert 0 <= payload["match_result"]["raw_score"] <= 100
    assert 0 <= payload["match_result"]["overall_score"] <= 100
    assert payload["advice"]["output_language"] == "en"
    assert any(
        "location not evaluated" in warning.casefold()
        for warning in payload["match_result"]["warnings"]
    )
    assert payload["advice"]["location_note"] is not None


@pytest.mark.parametrize(
    ("filename", "content", "status_code", "error_code"),
    [
        ("resume.txt", b"", 400, "empty_document"),
        ("resume.exe", b"synthetic content", 415, "unsupported_file_type"),
        ("resume.docx", b"not a docx archive", 422, "corrupted_document"),
    ],
)
def test_candidate_api_resume_document_errors(
    filename: str,
    content: bytes,
    status_code: int,
    error_code: str,
) -> None:
    """Empty, unsupported, and corrupted resumes return clear errors."""
    response = _client().post(
        "/candidate/analyze",
        files={"resume": (filename, content, "application/octet-stream")},
        data={"job_text": "Title: Synthetic role"},
    )

    assert response.status_code == status_code
    assert response.json()["detail"]["code"] == error_code


def test_candidate_api_rejects_encrypted_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Encrypted parser failures are translated without touching real files."""
    import cvmatch.api.routers.candidate as candidate_router

    def raise_encrypted(*args: object, **kwargs: object) -> object:
        raise EncryptedDocumentError("Synthetic encrypted document")

    monkeypatch.setattr(candidate_router, "parse_document", raise_encrypted)
    response = _client().post(
        "/candidate/analyze",
        files={"resume": _resume_file()},
        data={"job_text": "Title: Synthetic role"},
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "encrypted_document"


def test_candidate_api_rejects_oversized_resume() -> None:
    """The upload limit is checked before parsing or provider calls."""
    response = _client(max_upload_size_mb=1).post(
        "/candidate/analyze",
        files={"resume": ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
        data={"job_text": "Title: Synthetic role"},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "file_too_large"


def test_candidate_api_requires_exactly_one_job_input() -> None:
    """Missing and conflicting job inputs return actionable 400 errors."""
    client = _client()
    missing = client.post("/candidate/analyze", files={"resume": _resume_file()})
    both = client.post(
        "/candidate/analyze",
        files={"resume": _resume_file(), "job_file": _job_file()},
        data={"job_text": "Title: Synthetic role"},
    )

    assert missing.status_code == 400
    assert missing.json()["detail"]["code"] == "missing_job_input"
    assert both.status_code == 400
    assert both.json()["detail"]["code"] == "conflicting_job_inputs"


def test_candidate_api_explains_non_binding_score_cap() -> None:
    """The API distinguishes a triggered cap that did not lower a low raw score."""
    response = _client().post(
        "/candidate/analyze",
        files={"resume": ("resume.txt", b"Summary:\nJunior candidate.", "text/plain")},
        data={
            "job_text": (
                "Title: Senior Platform Engineer\n"
                "Must-Have Requirements:\n"
                "- Kubernetes production deployment\n"
                "Tech Stack:\n"
                "Kubernetes"
            )
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["match_result"]["raw_score"] <= 60.0
    assert any(
        "Cap triggered but not binding" in warning
        for warning in payload["match_result"]["warnings"]
    )
    assert "Cap triggered but not binding" in payload["match_result"]["explanation"]


@pytest.mark.parametrize(
    ("resume_name", "job_name"),
    [
        ("cv_en_backend_strong.txt", "job_backend_python.txt"),
        ("cv_es_fullstack_gaps.pdf", "job_es_fullstack.txt"),
    ],
)
def test_candidate_api_synthetic_end_to_end(resume_name: str, job_name: str) -> None:
    """Synthetic English and Spanish files complete the full API pipeline."""
    response = _client().post(
        "/candidate/analyze",
        files={"resume": _resume_file(resume_name), "job_file": _job_file(job_name)},
        data={"output_language": "auto"},
    )

    assert response.status_code == 200
    assert response.json()["match_result"]["evidence"]


def test_candidate_api_keeps_uploads_in_memory_and_out_of_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed request creates no files and does not log resume text."""
    monkeypatch.chdir(tmp_path)
    sentinel = "UNIQUE_SYNTHETIC_PRIVACY_SENTINEL"
    with caplog.at_level(logging.DEBUG):
        response = _client().post(
            "/candidate/analyze",
            files={"resume": ("resume.txt", f"Summary: {sentinel}".encode(), "text/plain")},
            data={"job_text": "Title: Synthetic role"},
        )

    assert response.status_code == 200
    assert list(tmp_path.rglob("*")) == []
    assert all(sentinel not in record.getMessage() for record in caplog.records)
