"""Unit tests for core Pydantic domain models and invariants."""

import pytest
from pydantic import ValidationError

from cvmatch.config import CATEGORY_WEIGHTS, HUMAN_DECISION_NOTICE
from cvmatch.core.models import (
    AnonymizationReport,
    AnonymizedCVData,
    CandidateAdvice,
    CategoryScore,
    ContactInfo,
    CVData,
    EvidenceSnippet,
    JobData,
    MatchResult,
    PriorityAction,
    RankedCandidate,
    RecruiterRanking,
    RequirementAssessment,
    SectionSuggestion,
)


def _sample_breakdown(score: float = 75.0) -> list[CategoryScore]:
    return [
        CategoryScore(
            category=name,
            weight=weight,
            raw_score=score,
            weighted_score=round(score * weight / 100.0, 2),
            rationale=f"Evaluated {name}.",
        )
        for name, weight in CATEGORY_WEIGHTS.items()
    ]


def test_cv_and_anonymized_cv_separation() -> None:
    """Contact and protected fields exist on CVData and are absent on AnonymizedCVData."""
    cv = CVData(
        contact=ContactInfo(
            full_name="Alex Rivera",
            email="alex@example.test",
            phone="+34 600 000 000",
        ),
        technical_skills=["Python", "FastAPI"],
        detected_language="en",
    )
    assert cv.contact.full_name == "Alex Rivera"

    anon = AnonymizedCVData(
        candidate_id="Candidate-001",
        technical_skills=cv.technical_skills,
        detected_language=cv.detected_language,
        anonymization_report=AnonymizationReport(
            redacted_categories=["full_name", "email", "phone"],
            redaction_count=3,
            passed=True,
        ),
    )
    assert "contact" not in AnonymizedCVData.model_fields
    assert "protected_metadata" not in AnonymizedCVData.model_fields
    assert anon.candidate_id == "Candidate-001"


def test_job_experience_range_validation() -> None:
    """JobData rejects max_years_experience < min_years_experience."""
    job = JobData(title="Backend Engineer", min_years_experience=2.0, max_years_experience=5.0)
    assert job.min_years_experience == 2.0

    with pytest.raises(ValidationError):
        JobData(title="Backend Engineer", min_years_experience=5.0, max_years_experience=2.0)


def test_match_result_invariants() -> None:
    """MatchResult enforces weight sum, score cap consistency, and quoted evidence."""
    valid = MatchResult(
        raw_score=82.0,
        overall_score=60.0,
        cap_applied=True,
        cap_value=60.0,
        capped_by_requirements=["Docker experience required"],
        category_breakdown=_sample_breakdown(82.0),
        met_requirements=[
            RequirementAssessment(
                requirement="Python 3.11+",
                is_must_have=True,
                status="met",
                evidence_refs=["skills"],
            )
        ],
        unmet_requirements=[
            RequirementAssessment(
                requirement="Docker experience required",
                is_must_have=True,
                status="unmet",
            )
        ],
        evidence=[
            EvidenceSnippet(
                source_section="technical_skills",
                quote="Python, FastAPI",
                supports_requirement="Python 3.11+",
            )
        ],
        explanation="Strong Python skills, capped due to missing Docker requirement.",
        confidence_level="medium",
    )
    assert valid.raw_score == 82.0
    assert valid.overall_score == 60.0

    # Bad weights sum
    bad_weights = _sample_breakdown()
    bad_weights[0] = bad_weights[0].model_copy(update={"weight": 10.0})
    with pytest.raises(ValidationError):
        MatchResult(
            raw_score=75.0,
            overall_score=75.0,
            category_breakdown=bad_weights,
            explanation="Invalid weights.",
            confidence_level="low",
        )

    # Cap applied without capped_by_requirements
    with pytest.raises(ValidationError):
        MatchResult(
            raw_score=80.0,
            overall_score=60.0,
            cap_applied=True,
            cap_value=60.0,
            capped_by_requirements=[],
            category_breakdown=_sample_breakdown(80.0),
            explanation="Missing cap reasons.",
            confidence_level="medium",
        )

    # Met requirements without quoted evidence
    with pytest.raises(ValidationError):
        MatchResult(
            raw_score=75.0,
            overall_score=75.0,
            category_breakdown=_sample_breakdown(75.0),
            met_requirements=[
                RequirementAssessment(requirement="Python", is_must_have=True, status="met")
            ],
            evidence=[],
            explanation="Missing evidence.",
            confidence_level="low",
        )


def test_candidate_advice_and_recruiter_ranking_guards() -> None:
    """RecruiterRanking enforces human_decision_notice and anonymization pass status."""
    match = MatchResult(
        raw_score=70.0,
        overall_score=70.0,
        category_breakdown=_sample_breakdown(70.0),
        explanation="Solid alignment.",
        confidence_level="medium",
    )
    advice = CandidateAdvice(
        match_result=match,
        missing_keywords=["Kubernetes"],
        rewrite_suggestions=[
            SectionSuggestion(
                section="experience",
                current_gap="No metrics",
                suggested_change="Add latency/throughput numbers where truthful.",
                rationale="Quantifies backend impact.",
            )
        ],
        improvement_priorities=[
            PriorityAction(
                priority="high",
                action="Clarify FastAPI deployment experience.",
                expected_impact="Strengthens must-have evidence.",
            )
        ],
    )
    assert advice.rewrite_suggestions[0].section == "experience"

    ranking = RecruiterRanking(
        job_title="Backend Engineer",
        ranked_candidates=[
            RankedCandidate(
                rank=1,
                candidate_id="Candidate-001",
                match_result=match,
                anonymization_report=AnonymizationReport(passed=True),
            )
        ],
    )
    assert ranking.human_decision_notice == HUMAN_DECISION_NOTICE

    with pytest.raises(ValidationError):
        RecruiterRanking(
            job_title="Backend Engineer",
            ranked_candidates=[],
            human_decision_notice="Automated decision",
        )

    with pytest.raises(ValidationError):
        RecruiterRanking(
            job_title="Backend Engineer",
            ranked_candidates=[
                RankedCandidate(
                    rank=1,
                    candidate_id="Candidate-001",
                    match_result=match,
                    anonymization_report=AnonymizationReport(passed=False),
                )
            ],
        )
