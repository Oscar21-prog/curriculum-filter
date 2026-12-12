"""Factory and exports for LLM clients."""

from cvmatch.config import Settings, get_settings
from cvmatch.core.llm.base import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    LLMValidationError,
    wrap_untrusted_data,
)
from cvmatch.core.llm.gemini import GeminiLLMClient
from cvmatch.core.llm.mock import MockLLMClient


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Instantiate the configured LLMClient implementation."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "mock":
        return MockLLMClient(max_retries=cfg.llm_max_retries)
    if cfg.llm_provider == "gemini":
        return GeminiLLMClient(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            max_retries=cfg.llm_max_retries,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    raise LLMConfigurationError(f"Unsupported LLM provider: {cfg.llm_provider}")


__all__ = [
    "GeminiLLMClient",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMProviderError",
    "LLMValidationError",
    "MockLLMClient",
    "create_llm_client",
    "wrap_untrusted_data",
]
