"""Shared pytest isolation fixtures."""

import pytest

_PROVIDER_ENVIRONMENT = (
    "LLM_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "EMBEDDING_PROVIDER",
)


@pytest.fixture(autouse=True)
def clear_provider_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the default suite independent from provider variables in the shell."""
    for variable in _PROVIDER_ENVIRONMENT:
        monkeypatch.delenv(variable, raising=False)
