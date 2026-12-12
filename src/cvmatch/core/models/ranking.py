"""Pydantic models for Recruiter mode anonymized ranking."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cvmatch.config import HUMAN_DECISION_NOTICE
from cvmatch.core.models.common import ResolvedLanguage
from cvmatch.core.models.cv import AnonymizationReport
from cvmatch.core.models.match import MatchResult


class RankedCandidate(BaseModel):
    """Single anonymized candidate entry in a recruiter ranking."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    candidate_id: str = Field(pattern=r"^Candidate-\d{3,}$")
    match_result: MatchResult
    anonymization_report: AnonymizationReport


class RecruiterError(BaseModel):
    """Non-fatal failure for one uploaded recruiter-mode resume."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    code: str
    message: str


class RecruiterRanking(BaseModel):
    """Explained ranking of anonymized candidates for a single job posting."""

    model_config = ConfigDict(extra="forbid")

    job_title: str = Field(min_length=1)
    ranked_candidates: list[RankedCandidate] = Field(default_factory=list)
    errors: list[RecruiterError] = Field(default_factory=list)
    output_language: ResolvedLanguage = "en"
    limitations: list[str] = Field(default_factory=list)
    human_decision_notice: str = HUMAN_DECISION_NOTICE

    @model_validator(mode="after")
    def validate_responsibility_guards(self) -> "RecruiterRanking":
        """Enforce mandatory anonymization and human-decision notice invariants."""
        if self.human_decision_notice != HUMAN_DECISION_NOTICE:
            raise ValueError("human_decision_notice must match the mandatory responsibility text")

        for candidate in self.ranked_candidates:
            if not candidate.anonymization_report.passed:
                raise ValueError(
                    f"Candidate {candidate.candidate_id} failed anonymization and cannot be ranked"
                )
        return self
