"""Pydantic models for match scoring and explainability."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cvmatch.core.models.common import ResolvedLanguage


class CategoryScore(BaseModel):
    """Score contribution for a single evaluation category."""

    model_config = ConfigDict(extra="forbid")

    category: str
    weight: float = Field(ge=0.0, le=100.0)
    raw_score: float = Field(ge=0.0, le=100.0)
    weighted_score: float = Field(ge=0.0, le=100.0)
    rationale: str = Field(min_length=1)


class RequirementAssessment(BaseModel):
    """Evaluation status of a single job requirement."""

    model_config = ConfigDict(extra="forbid")

    requirement: str
    is_must_have: bool
    status: Literal["met", "partial", "unmet", "uncertain"]
    evidence_refs: list[str] = Field(default_factory=list)


class EvidenceSnippet(BaseModel):
    """Quoted snippet from the resume supporting a matching claim."""

    model_config = ConfigDict(extra="forbid")

    source_section: str
    quote: str = Field(min_length=1)
    supports_requirement: str


class MatchResult(BaseModel):
    """Explainable resume-to-job match result with transparent score capping."""

    model_config = ConfigDict(extra="forbid")

    raw_score: float = Field(ge=0.0, le=100.0)
    overall_score: float = Field(ge=0.0, le=100.0)
    cap_applied: bool = False
    cap_value: float | None = Field(default=None, ge=0.0, le=100.0)
    capped_by_requirements: list[str] = Field(default_factory=list)
    category_breakdown: list[CategoryScore] = Field(min_length=1)
    met_requirements: list[RequirementAssessment] = Field(default_factory=list)
    unmet_requirements: list[RequirementAssessment] = Field(default_factory=list)
    evidence: list[EvidenceSnippet] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    confidence_level: Literal["low", "medium", "high"]
    output_language: ResolvedLanguage = "en"
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_invariants(self) -> "MatchResult":
        """Validate weight sum, cap consistency, and evidence backing."""
        total_weight = sum(item.weight for item in self.category_breakdown)
        if abs(total_weight - 100.0) > 1e-6:
            raise ValueError(f"Category weights must sum to 100.0, got {total_weight}")

        if self.cap_applied:
            if self.cap_value is None:
                raise ValueError("cap_value must be set when cap_applied is True")
            if not self.capped_by_requirements:
                raise ValueError(
                    "capped_by_requirements must be non-empty when cap_applied is True"
                )
            if self.overall_score > self.cap_value + 1e-6:
                raise ValueError("overall_score cannot exceed cap_value when cap_applied is True")
        elif self.overall_score > self.raw_score + 1e-6:
            raise ValueError("overall_score cannot exceed raw_score")

        if self.met_requirements and not self.evidence:
            raise ValueError("evidence must be provided when met_requirements is non-empty")

        return self
