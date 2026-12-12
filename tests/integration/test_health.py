"""Integration tests for FastAPI application health and error handling."""

from fastapi.testclient import TestClient

from cvmatch.api.app import create_app
from cvmatch.config import Settings


def test_health_endpoint() -> None:
    """GET /health returns service metadata and active provider names."""
    app = create_app(Settings(_env_file=None, llm_provider="mock", embedding_provider="mock"))
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "CVMatch"
    assert payload["llm_provider"] == "mock"
    assert payload["embedding_provider"] == "mock"
    assert "gemini_api_key" not in payload
