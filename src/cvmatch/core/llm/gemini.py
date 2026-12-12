"""Google Gemini implementation of the LLMClient interface."""

import re
import time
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

_TRANSIENT_STATUS_CODES = frozenset({429, 503})
_MAX_TRANSIENT_ATTEMPTS = 3


def _status_code_from_error(exc: Exception) -> int | None:
    """Extract a useful HTTP status code from common SDK exception shapes."""
    candidates: list[Any] = [exc, getattr(exc, "response", None)]
    for candidate in candidates:
        if candidate is None:
            continue
        for attribute in ("status_code", "code", "status"):
            value = getattr(candidate, attribute, None)
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                match = re.search(r"\b(400|404|429|503)\b", value)
                if match:
                    return int(match.group(1))
    match = re.search(r"\b(400|404|429|503)\b", str(exc))
    return int(match.group(1)) if match else None


def _is_transient_error(exc: Exception) -> bool:
    """Return whether Gemini should be retried for this provider error."""
    return _status_code_from_error(exc) in _TRANSIENT_STATUS_CODES


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert a Pydantic JSON schema to the subset accepted by Gemini.

    The returned schema is a new object. Pydantic remains the source of truth for
    validating Gemini's response after generation; this function only adapts the
    request schema to Gemini's response-schema dialect.
    """
    definitions = schema.get("$defs", {})
    if not isinstance(definitions, dict):
        definitions = {}

    def transform(node: Any, resolving: tuple[str, ...] = ()) -> Any:
        if isinstance(node, list):
            return [transform(item, resolving) for item in node]
        if not isinstance(node, dict):
            return node

        reference = node.get("$ref")
        if reference is not None:
            if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
                raise ValueError(f"Unsupported JSON schema reference: {reference!r}")
            definition_name = reference.removeprefix("#/$defs/")
            if definition_name in resolving:
                raise ValueError(f"Cyclic JSON schema reference: {definition_name!r}")
            definition = definitions.get(definition_name)
            if not isinstance(definition, dict):
                raise ValueError(f"Missing JSON schema definition: {definition_name!r}")

            resolved = transform(definition, (*resolving, definition_name))
            siblings = {key: value for key, value in node.items() if key != "$ref"}
            if siblings and isinstance(resolved, dict):
                resolved = {**resolved, **siblings}
                return transform(resolved, resolving)
            return resolved

        any_of = node.get("anyOf")
        if isinstance(any_of, list) and len(any_of) == 2:
            null_variants = [
                variant
                for variant in any_of
                if isinstance(variant, dict) and variant.get("type") == "null"
            ]
            non_null_variants = [variant for variant in any_of if variant not in null_variants]
            if len(null_variants) == 1 and len(non_null_variants) == 1:
                nullable_schema = transform(non_null_variants[0], resolving)
                if isinstance(nullable_schema, dict):
                    nullable_schema = {
                        **nullable_schema,
                        "nullable": True,
                    }
                    siblings = {key: value for key, value in node.items() if key != "anyOf"}
                    if siblings:
                        nullable_schema.update(transform(siblings, resolving))
                    return nullable_schema

        return {
            key: transform(value, resolving)
            for key, value in node.items()
            if key
            not in {
                "$defs",
                "$ref",
                "additionalProperties",
                "additional_properties",
                "default",
                "title",
            }
        }

    transformed = transform(schema)
    if not isinstance(transformed, dict):  # pragma: no cover - root schemas are objects
        raise TypeError("JSON schema root must be an object")
    return transformed


class GeminiLLMClient(LLMClient):
    """Real LLM client backed by Google Gemini (google-genai SDK)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-3.1-flash-lite",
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

    def _generate_content(self, *, contents: str, config: Any) -> Any:
        """Call Gemini with bounded exponential backoff for transient HTTP errors."""
        attempts = min(self._max_retries + 1, _MAX_TRANSIENT_ATTEMPTS)
        for attempt in range(attempts):
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:  # pragma: no cover - provider-specific SDK errors
                is_last_attempt = attempt == attempts - 1
                if is_last_attempt or not _is_transient_error(exc):
                    raise LLMProviderError(f"Gemini request failed: {exc}") from exc
                time.sleep(min(0.25 * (2**attempt), 1.0))
        raise LLMProviderError("Gemini request failed after transient-error retries.")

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
            response = self._generate_content(
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=to_gemini_schema(response_model.model_json_schema()),
                    temperature=0.0,
                ),
            )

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
        response = self._generate_content(
            contents=wrapped_data,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )

        text = getattr(response, "text", None)
        if not text:
            raise LLMProviderError("Gemini returned an empty text response.")
        return str(text)
