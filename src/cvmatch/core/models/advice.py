"""Pydantic models for Candidate mode improvement advice."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cvmatch.core.models.common import ResolvedLanguage
from cvmatch.core.models.match import MatchResult


class SectionSuggestion(BaseModel):
    """Concrete rewrite suggestion targeting a specific resume section."""

    model_config = ConfigDict(extra="forbid")

    section: Literal[
        "summary",
        "experience",
        "skills",
        "projects",
        "education",
        "languages",
        "certifications",
    ]
    current_gap: str = Field(min_length=1)
    suggested_change: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class PriorityAction(BaseModel):
    """Prioritized action item for improving resume alignment."""

    model_config = ConfigDict(extra="forbid")

    priority: Literal["high", "medium", "low"]
    action: str = Field(min_length=1)
    expected_impact: str = Field(min_length=1)


class CandidateAdvice(BaseModel):
    """Actionable resume tailoring advice derived from a MatchResult."""

    model_config = ConfigDict(extra="forbid")

    match_result: MatchResult
    missing_keywords: list[str] = Field(default_factory=list)
    rewrite_suggestions: list[SectionSuggestion] = Field(default_factory=list)
    improvement_priorities: list[PriorityAction] = Field(default_factory=list)
    output_language: ResolvedLanguage = "en"
    location_note: str | None = None
    disclaimer: str = (
        "This advice supports honest resume tailoring and does not guarantee selection."
    )
