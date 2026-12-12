"""Pydantic models for structured job postings."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cvmatch.core.models.common import DetectedLanguage


class LanguageRequirement(BaseModel):
    """Language requirement from a job posting."""

    model_config = ConfigDict(extra="forbid")

    language: str
    level: str | None = None
    mandatory: bool = True


class JobData(BaseModel):
    """Structured job posting representation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    company: str | None = None
    must_have_requirements: list[str] = Field(default_factory=list)
    nice_to_have_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    min_years_experience: float | None = Field(default=None, ge=0.0)
    max_years_experience: float | None = Field(default=None, ge=0.0)
    languages: list[LanguageRequirement] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)
    location: str | None = None
    work_mode: Literal["onsite", "hybrid", "remote", "unspecified"] = "unspecified"
    detected_language: DetectedLanguage = "unknown"
    injection_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_experience_range(self) -> "JobData":
        """Ensure max_years_experience is not less than min_years_experience."""
        if (
            self.min_years_experience is not None
            and self.max_years_experience is not None
            and self.max_years_experience < self.min_years_experience
        ):
            raise ValueError("max_years_experience must be >= min_years_experience")
        return self
