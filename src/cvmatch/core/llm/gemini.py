"""Google Gemini implementation of the LLMClient interface."""

from typing import Any

from google import genai
from google.genai import types

from cvmatch.core.llm.base import (
    LLMClient,
    LLMConfigurationError,
    LLMProviderError,
    ModelT,
    validate_json_with_retries,
    wrap_untrusted_data,
)


class GeminiLLMClient(LLMClient):
    """Real LLM client backed by Google Gemini (google-genai SDK)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-2.5-flash",
        max_retries: int = 2,
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMConfigurationError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self._model = model
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._client = client if client is not None else genai.Client(api_key=api_key)

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "gemini"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_data: str,
        response_model: type[ModelT],
    ) -> ModelT:
        """Request structured JSON output from Gemini and validate with Pydantic."""
        wrapped_data = wrap_untrusted_data(user_data)

        def fetch_raw_json(_attempt: int, last_error: str | None) -> str:
            contents = wrapped_data
            if last_error:
                contents = (
                    f"{wrapped_data}\n\n"
                    f"Previous JSON failed schema validation: {last_error}. "
                    "Return valid JSON matching the required schema."
                )
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=response_model,
                        temperature=0.0,
                    ),
                )
            except Exception as exc:  # pragma: no cover - network/SDK errors mapped cleanly
                raise LLMProviderError(f"Gemini request failed: {exc}") from exc

            text = getattr(response, "text", None)
            if not text:
                raise LLMProviderError("Gemini returned an empty response payload.")
            return str(text)

        return validate_json_with_retries(
            fetch_raw_json=fetch_raw_json,
            response_model=response_model,
            max_retries=self._max_retries,
        )

    def generate_text(self, *, system_prompt: str, user_data: str) -> str:
        """Request plain text generation from Gemini."""
        wrapped_data = wrap_untrusted_data(user_data)
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=wrapped_data,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                ),
            )
        except Exception as exc:  # pragma: no cover - network/SDK errors mapped cleanly
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        text = getattr(response, "text", None)
        if not text:
            raise LLMProviderError("Gemini returned an empty text response.")
        return str(text)
