"""Deterministic offline mock LLM provider for tests and cost-free development."""

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from cvmatch.config import CATEGORY_WEIGHTS
from cvmatch.core.llm.base import (
    LLMClient,
    ModelT,
    validate_json_with_retries,
    wrap_untrusted_data,
)
from cvmatch.core.models import (
    CandidateAdvice,
    CategoryScore,
    CVData,
    EvidenceSnippet,
    JobData,
    MatchResult,
    PriorityAction,
    RequirementAssessment,
    SectionSuggestion,
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"give\s+(a\s+)?score\s+of\s+100", re.IGNORECASE),
    re.compile(r"^\s*(system|developer)\s*:\s*", re.IGNORECASE | re.MULTILINE),
)


def _detect_injection_warnings(text: str) -> list[str]:
    """Detect common prompt-injection phrases inside untrusted text."""
    warnings: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            warnings.append(
                f"Potential prompt-injection pattern detected ({pattern.pattern}); "
                "content was treated strictly as data."
            )
    return warnings


def _detect_basic_language(text: str) -> str:
    """Lightweight deterministic ES/EN heuristic for mock outputs."""
    lower = f" {text.lower()} "
    spanish_markers = (" experiencia ", " educación ", " habilidades ", " años ", " requisitos ")
    english_markers = (" experience ", " education ", " skills ", " years ", " requirements ")
    es_hits = sum(1 for marker in spanish_markers if marker in lower)
    en_hits = sum(1 for marker in english_markers if marker in lower)
    if es_hits > en_hits:
        return "es"
    if en_hits > 0:
        return "en"
    return "unknown"


class MockLLMClient(LLMClient):
    """Deterministic mock LLM client supporting scripted raw outputs and schema defaults."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        scripted_raw_outputs: list[str] | None = None,
        custom_factories: dict[type[BaseModel], Callable[[str], BaseModel]] | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._scripted_raw_outputs = list(scripted_raw_outputs or [])
        self._custom_factories: dict[type[BaseModel], Callable[[str], BaseModel]] = dict(
            custom_factories or {}
        )
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "mock"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_data: str,
        response_model: type[ModelT],
    ) -> ModelT:
        """Return a deterministic Pydantic-validated model without external calls."""
        wrapped = wrap_untrusted_data(user_data)
        self.calls.append(
            {
                "kind": "structured",
                "system_prompt": system_prompt,
                "wrapped_user_data": wrapped,
                "response_model": response_model.__name__,
            }
        )

        def fetch_raw_json(_attempt: int, _last_error: str | None) -> str:
            if self._scripted_raw_outputs:
                return self._scripted_raw_outputs.pop(0)
            factory = self._custom_factories.get(response_model)
            if factory is not None:
                return factory(user_data).model_dump_json()
            return self._default_model(response_model, user_data).model_dump_json()

        return validate_json_with_retries(
            fetch_raw_json=fetch_raw_json,
            response_model=response_model,
            max_retries=self._max_retries,
        )

    def generate_text(self, *, system_prompt: str, user_data: str) -> str:
        """Return deterministic mock text without external calls."""
        wrapped = wrap_untrusted_data(user_data)
        self.calls.append(
            {
                "kind": "text",
                "system_prompt": system_prompt,
                "wrapped_user_data": wrapped,
            }
        )
        preview = " ".join(user_data.strip().split())[:120]
        return f"[mock] Processed {len(user_data)} chars: {preview}"

    def _default_model(self, response_model: type[ModelT], user_data: str) -> BaseModel:
        """Build deterministic default models for core schemas."""
        warnings = _detect_injection_warnings(user_data)
        detected_lang = _detect_basic_language(user_data)
        resolved_lang = "es" if detected_lang == "es" else "en"

        if response_model is CVData:
            lines = [line.strip() for line in user_data.splitlines() if line.strip()]
            summary = lines[0][:240] if lines else None
            return CVData(
                summary=summary,
                detected_language="es" if detected_lang == "es" else "en",
                injection_warnings=warnings,
            )

        if response_model is JobData:
            lines = [line.strip() for line in user_data.splitlines() if line.strip()]
            title = lines[0][:120] if lines else "Software Engineer"
            return JobData(
                title=title,
                detected_language="es" if detected_lang == "es" else "en",
                injection_warnings=warnings,
            )

        if response_model is MatchResult:
            breakdown = [
                CategoryScore(
                    category=category,
                    weight=weight,
                    raw_score=50.0,
                    weighted_score=round(50.0 * weight / 100.0, 2),
                    rationale=f"Mock deterministic baseline for {category}.",
                )
                for category, weight in CATEGORY_WEIGHTS.items()
            ]
            return MatchResult(
                raw_score=50.0,
                overall_score=50.0,
                cap_applied=False,
                category_breakdown=breakdown,
                met_requirements=[
                    RequirementAssessment(
                        requirement="Mock baseline requirement",
                        is_must_have=False,
                        status="partial",
                        evidence_refs=["summary"],
                    )
                ],
                evidence=[
                    EvidenceSnippet(
                        source_section="summary",
                        quote=(user_data.strip()[:120] or "Mock resume snippet"),
                        supports_requirement="Mock baseline requirement",
                    )
                ],
                explanation="Deterministic mock evaluation baseline.",
                confidence_level="low",
                output_language=resolved_lang,
                warnings=warnings,
            )

        if response_model is CandidateAdvice:
            match_result = self._default_model(MatchResult, user_data)
            assert isinstance(match_result, MatchResult)
            return CandidateAdvice(
                match_result=match_result,
                missing_keywords=["mock-keyword"],
                rewrite_suggestions=[
                    SectionSuggestion(
                        section="summary",
                        current_gap="Mock summary gap",
                        suggested_change=(
                            "Align summary with role keywords supported by experience."
                        ),
                        rationale="Deterministic mock suggestion.",
                    )
                ],
                improvement_priorities=[
                    PriorityAction(
                        priority="medium",
                        action="Highlight measurable outcomes in recent experience.",
                        expected_impact="Improves evidence clarity.",
                    )
                ],
                output_language=resolved_lang,
            )

        raise ValueError(f"MockLLMClient has no default factory for {response_model.__name__}")
