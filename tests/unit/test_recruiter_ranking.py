"""Fairness and deterministic tie-breaking tests for Recruiter mode."""

from cvmatch.config import CATEGORY_WEIGHTS
from cvmatch.core.anonymization import (
    anonymize_cv,
    anonymized_cv_to_text,
    assign_stable_candidate_ids,
)
from cvmatch.core.matching import MockEmbeddingClient, score_match
from cvmatch.core.models import (
    CategoryScore,
    ContactInfo,
    CVData,
    EvidenceSnippet,
    JobData,
    MatchResult,
    RankedCandidate,
    RequirementAssessment,
)


def _match(score: float, met_count: int) -> MatchResult:
    """Build a valid synthetic result with a controlled must-have count."""
    evidence = [
        EvidenceSnippet(
            source_section="summary",
            quote=f"Evidence {index}",
            supports_requirement=f"Requirement {index}",
        )
        for index in range(met_count)
    ]
    met = [
        RequirementAssessment(
            requirement=f"Requirement {index}",
            is_must_have=True,
            status="met",
            evidence_refs=["summary"],
        )
        for index in range(met_count)
    ]
    breakdown = [
        CategoryScore(
            category=category,
            weight=weight,
            raw_score=score,
            weighted_score=score * weight / 100.0,
            rationale="Synthetic tie-break result.",
        )
        for category, weight in CATEGORY_WEIGHTS.items()
    ]
    return MatchResult(
        raw_score=score,
        overall_score=score,
        category_breakdown=breakdown,
        met_requirements=met,
        evidence=evidence,
        explanation="Synthetic result.",
        confidence_level="medium",
    )


def test_recruiter_tie_breaking_is_deterministic() -> None:
    """Equal scores resolve by must-have coverage and then anonymous ID."""
    from cvmatch.api.routers.recruiter import _sort_candidates

    candidates = [
        RankedCandidate(
            rank=1,
            candidate_id="Candidate-002",
            match_result=_match(75.0, 1),
            anonymization_report={"passed": True},
        ),
        RankedCandidate(
            rank=1,
            candidate_id="Candidate-001",
            match_result=_match(75.0, 1),
            anonymization_report={"passed": True},
        ),
    ]

    assert [item.candidate_id for item in _sort_candidates(candidates)] == [
        "Candidate-001",
        "Candidate-002",
    ]
    assert [item.candidate_id for item in _sort_candidates(list(reversed(candidates)))] == [
        "Candidate-001",
        "Candidate-002",
    ]


def test_anonymized_ranking_is_invariant_to_protected_attributes() -> None:
    """Names and protected text do not change the anonymized score."""
    job = JobData(title="Backend Engineer", tech_stack=["Python"])
    variants = [
        CVData(
            contact=ContactInfo(full_name="Ana Example"),
            summary="Age: 25. Nationality: Spanish. Female. Python backend developer.",
            technical_skills=["Python"],
        ),
        CVData(
            contact=ContactInfo(full_name="Luis Example"),
            summary="Age: 54. Nationality: Colombian. Male. Python backend developer.",
            technical_skills=["Python"],
        ),
    ]
    results = [
        score_match(
            anonymize_cv(variant),
            job,
            embedding_client=MockEmbeddingClient(),
        )
        for variant in variants
    ]

    assert results[0].raw_score == results[1].raw_score
    assert results[0].overall_score == results[1].overall_score
    assert results[0].category_breakdown == results[1].category_breakdown


def test_swapping_names_does_not_change_content_based_candidate_order() -> None:
    """Stable IDs follow anonymized professional content, not contact names or upload order."""
    first = CVData(
        contact=ContactInfo(full_name="Ana Example"),
        summary="Python backend developer with API experience.",
        technical_skills=["Python"],
    )
    second = CVData(
        contact=ContactInfo(full_name="Luis Example"),
        summary="Python backend developer with testing experience.",
        technical_skills=["Python", "pytest"],
    )
    original = assign_stable_candidate_ids([anonymize_cv(first), anonymize_cv(second)])
    swapped_names = assign_stable_candidate_ids(
        [
            anonymize_cv(
                first.model_copy(update={"contact": ContactInfo(full_name="Luis Example")})
            ),
            anonymize_cv(
                second.model_copy(update={"contact": ContactInfo(full_name="Ana Example")})
            ),
        ]
    )

    original_ids = {anonymized_cv_to_text(item): item.candidate_id for item in original}
    swapped_ids = {anonymized_cv_to_text(item): item.candidate_id for item in swapped_names}
    assert original_ids == swapped_ids
