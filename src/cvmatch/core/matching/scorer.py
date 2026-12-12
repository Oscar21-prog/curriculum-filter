"""Hybrid resume-to-job matching engine operating strictly on AnonymizedCVData."""

import re
from typing import Literal

from cvmatch.config import CATEGORY_WEIGHTS, get_settings
from cvmatch.core.matching.embeddings import (
    EmbeddingClient,
    cosine_similarity,
    create_embedding_client,
)
from cvmatch.core.matching.rules import (
    build_job_skill_targets,
    collect_cv_text_segments,
    estimate_experience_years,
    evaluate_languages,
    evaluate_requirement,
)
from cvmatch.core.matching.skills import collect_cv_skill_evidence
from cvmatch.core.models import (
    AnonymizationReport,
    AnonymizedCVData,
    CategoryScore,
    CVData,
    EvidenceSnippet,
    JobData,
    MatchResult,
    OutputLanguage,
    RequirementAssessment,
    ResolvedLanguage,
)


def cv_to_stripped_view(cv: CVData, *, candidate_id: str = "Candidate-001") -> AnonymizedCVData:
    """Convert CVData into an AnonymizedCVData view with contact/protected fields removed.

    Note: Full free-text PII redaction for Recruiter mode lives in core.anonymization
    (Phase 5). This helper ensures the matching engine never receives contact or
    protected_metadata fields.
    """
    summary = cv.summary
    if summary:
        for pii in (cv.contact.full_name, cv.contact.email, cv.contact.phone, cv.contact.address):
            if pii and pii.strip():
                summary = re.sub(re.escape(pii.strip()), "[REDACTED]", summary, flags=re.IGNORECASE)

    return AnonymizedCVData(
        candidate_id=candidate_id,
        summary=summary,
        experience=cv.experience,
        education=cv.education,
        technical_skills=cv.technical_skills,
        soft_skills=cv.soft_skills,
        languages=cv.languages,
        certifications=cv.certifications,
        projects=cv.projects,
        detected_language=cv.detected_language,
        injection_warnings=cv.injection_warnings,
        anonymization_report=AnonymizationReport(
            redacted_categories=["contact", "protected_metadata"],
            redaction_count=2,
            passed=True,
            notes=["Structured contact and protected metadata stripped prior to matching."],
        ),
    )


def resolve_output_language(
    requested: OutputLanguage,
    *,
    job: JobData,
    cv: AnonymizedCVData | None = None,
    prefer_cv: bool = False,
) -> ResolvedLanguage:
    """Resolve auto/es/en output language following mode conventions."""
    if requested in ("es", "en"):
        return requested
    if prefer_cv and cv is not None and cv.detected_language in ("es", "en"):
        return cv.detected_language
    if job.detected_language in ("es", "en"):
        return job.detected_language
    if cv is not None and cv.detected_language in ("es", "en"):
        return cv.detected_language
    return "en"


def _build_job_profile_text(job: JobData) -> str:
    parts = [
        job.title,
        *job.must_have_requirements,
        *job.nice_to_have_requirements,
        *job.responsibilities,
        *job.tech_stack,
    ]
    return "\n".join(p for p in parts if p.strip())


def _build_cv_profile_text(cv: AnonymizedCVData) -> str:
    parts: list[str] = []
    if cv.summary:
        parts.append(cv.summary)
    for exp in cv.experience:
        parts.append(f"{exp.role} {exp.description} {' '.join(exp.technologies)}".strip())
    for proj in cv.projects:
        parts.append(f"{proj.name} {proj.description} {' '.join(proj.technologies)}".strip())
    if cv.technical_skills:
        parts.append(", ".join(cv.technical_skills))
    return "\n".join(p for p in parts if p.strip())


def score_match(
    cv: AnonymizedCVData,
    job: JobData,
    *,
    embedding_client: EmbeddingClient | None = None,
    must_have_score_cap: float | None = None,
    output_language: OutputLanguage = "auto",
    prefer_cv_language: bool = False,
    evaluate_location: bool = True,
) -> MatchResult:
    """Score an anonymized resume against a job posting using fixed 25/25/25/10/10/5 weights."""
    if not isinstance(cv, AnonymizedCVData):
        raise TypeError("score_match requires AnonymizedCVData; raw CVData is forbidden.")
    settings = get_settings()
    embedder = embedding_client or create_embedding_client(settings)
    cap_threshold = (
        must_have_score_cap if must_have_score_cap is not None else settings.must_have_score_cap
    )
    resolved_lang = resolve_output_language(
        output_language, job=job, cv=cv, prefer_cv=prefer_cv_language
    )

    skill_evidence = collect_cv_skill_evidence(cv)
    segments = collect_cv_text_segments(cv)
    warnings: list[str] = list(cv.injection_warnings)
    evidence: list[EvidenceSnippet] = []

    # 1. Mandatory requirements & mandatory languages (25%)
    must_assessments: list[RequirementAssessment] = []
    for req in job.must_have_requirements:
        assessment, snippet = evaluate_requirement(
            req,
            is_must_have=True,
            cv=cv,
            skill_evidence=skill_evidence,
            segments=segments,
            embedding_client=embedder,
        )
        must_assessments.append(assessment)
        if snippet is not None:
            evidence.append(snippet)

    lang_assessments, lang_evidence, lang_subscore = evaluate_languages(cv, job)
    evidence.extend(lang_evidence)

    mandatory_items = [
        *must_assessments,
        *[a for a in lang_assessments if a.is_must_have],
    ]
    if mandatory_items:
        mandatory_points = sum(
            1.0 if a.status == "met" else (0.5 if a.status == "partial" else 0.0)
            for a in mandatory_items
        )
        mandatory_raw = round((mandatory_points / len(mandatory_items)) * 100.0, 2)
        mandatory_rationale = (
            f"{sum(1 for a in mandatory_items if a.status == 'met')}/{len(mandatory_items)} "
            "mandatory requirements met."
        )
    else:
        mandatory_raw = 100.0
        mandatory_rationale = "No explicit mandatory requirements specified in job posting."

    # 2. Technical skill coverage (25%)
    target_skills = build_job_skill_targets(job)
    if target_skills:
        matched_targets = [s for s in target_skills if s in skill_evidence]
        skills_raw = round((len(matched_targets) / len(target_skills)) * 100.0, 2)
        for skill in matched_targets[:5]:
            section, quote = skill_evidence[skill]
            evidence.append(
                EvidenceSnippet(
                    source_section=section,
                    quote=quote,
                    supports_requirement=f"Tech stack: {skill}",
                )
            )
        skills_rationale = (
            f"Matched {len(matched_targets)}/{len(target_skills)} target technical skills."
        )
    else:
        skills_raw = 50.0
        skills_rationale = "Job posting specifies no explicit tech stack; neutral score assigned."

    # 3. Semantic relevance via embeddings (25%)
    job_text = _build_job_profile_text(job)
    cv_text = _build_cv_profile_text(cv)
    if job_text and cv_text:
        job_vec, cv_vec = embedder.embed_texts([job_text, cv_text])
        sim = cosine_similarity(job_vec, cv_vec)
        semantic_raw = round(sim * 100.0, 2)
        semantic_rationale = (
            f"Multilingual embedding cosine similarity={sim:.3f} via {embedder.provider_name}."
        )
    else:
        semantic_raw = 0.0
        semantic_rationale = "Insufficient professional text for semantic comparison."

    # 4. Experience alignment (10%)
    est_years, exp_quote = estimate_experience_years(cv)
    if job.min_years_experience is not None and job.min_years_experience > 0:
        ratio = min(1.0, est_years / job.min_years_experience)
        exp_raw = round(ratio * 100.0, 2)
        exp_rationale = (
            f"Estimated {est_years:.1f} years vs {job.min_years_experience:.1f}+ required."
        )
        if exp_quote and est_years > 0:
            evidence.append(
                EvidenceSnippet(
                    source_section="experience",
                    quote=exp_quote,
                    supports_requirement=f"{job.min_years_experience:.1f}+ years experience",
                )
            )
    elif cv.experience:
        exp_raw = 100.0
        exp_rationale = (
            f"Job specifies no minimum years; candidate lists {len(cv.experience)} role(s)."
        )
    else:
        exp_raw = 50.0
        exp_rationale = "Job specifies no minimum years; candidate lists no experience entries."

    # 5. Languages, location & work mode (10%)
    location_not_evaluated = job.work_mode in ("onsite", "hybrid") and not evaluate_location
    if job.work_mode in ("remote", "unspecified"):
        mode_subscore = 100.0
        mode_note = f"work_mode={job.work_mode} adds no location penalty."
    elif location_not_evaluated:
        mode_subscore = 100.0
        mode_note = (
            "Location not evaluated for onsite/hybrid compatibility; candidate location was not "
            "used in scoring."
        )
        if resolved_lang == "es":
            mode_note = (
                "Ubicación no evaluada para compatibilidad presencial/híbrida; la ubicación del "
                "candidato no se utilizó en la puntuación."
            )
        warnings.append(mode_note)
    else:
        mode_subscore = 50.0
        mode_note = (
            f"work_mode={job.work_mode} location eligibility left neutral after PII stripping."
        )
        warnings.append("Candidate city/address is stripped before scoring; verify location fit.")

    if job.languages:
        lang_mode_raw = round(0.7 * lang_subscore + 0.3 * mode_subscore, 2)
    else:
        lang_mode_raw = round(mode_subscore, 2)
    lang_mode_rationale = f"Language score={lang_subscore:.1f}%; {mode_note}"

    # 6. Nice-to-have requirements (5%)
    nice_assessments: list[RequirementAssessment] = []
    for req in job.nice_to_have_requirements:
        assessment, snippet = evaluate_requirement(
            req,
            is_must_have=False,
            cv=cv,
            skill_evidence=skill_evidence,
            segments=segments,
            embedding_client=embedder,
        )
        nice_assessments.append(assessment)
        if snippet is not None:
            evidence.append(snippet)

    if nice_assessments:
        nice_points = sum(
            1.0 if a.status == "met" else (0.5 if a.status == "partial" else 0.0)
            for a in nice_assessments
        )
        nice_raw = round((nice_points / len(nice_assessments)) * 100.0, 2)
        nice_rationale = (
            f"{sum(1 for a in nice_assessments if a.status == 'met')}/{len(nice_assessments)} "
            "nice-to-have requirements met."
        )
    else:
        nice_raw = 100.0
        nice_rationale = "No nice-to-have requirements stated; full baseline credit."

    raw_by_category = {
        "mandatory_rules": (mandatory_raw, mandatory_rationale),
        "technical_skills": (skills_raw, skills_rationale),
        "semantic_relevance": (semantic_raw, semantic_rationale),
        "experience_alignment": (exp_raw, exp_rationale),
        "languages_location_mode": (lang_mode_raw, lang_mode_rationale),
        "nice_to_have": (nice_raw, nice_rationale),
    }

    category_breakdown = [
        CategoryScore(
            category=cat_name,
            weight=weight,
            raw_score=raw_by_category[cat_name][0],
            weighted_score=round(raw_by_category[cat_name][0] * weight / 100.0, 2),
            rationale=raw_by_category[cat_name][1],
        )
        for cat_name, weight in CATEGORY_WEIGHTS.items()
    ]

    raw_score = round(sum(item.raw_score * item.weight / 100.0 for item in category_breakdown), 2)

    all_assessments = [*must_assessments, *lang_assessments, *nice_assessments]
    met_requirements = [a for a in all_assessments if a.status in ("met", "partial")]
    unmet_requirements = [a for a in all_assessments if a.status == "unmet"]
    capped_by = [a.requirement for a in unmet_requirements if a.is_must_have]

    if capped_by:
        cap_applied = True
        cap_value: float | None = cap_threshold
        overall_score = round(min(raw_score, cap_threshold), 2)
        if raw_score > cap_threshold:
            warnings.append(
                f"Score capped at {cap_threshold:.1f}/100 (raw score {raw_score:.1f}) due to unmet "
                f"mandatory requirement(s): {', '.join(capped_by)}."
            )
        else:
            warnings.append(
                f"Cap triggered but not binding (raw score {raw_score:.1f} is already below "
                f"{cap_threshold:.1f}). Unmet mandatory requirement(s): {', '.join(capped_by)}."
            )
    else:
        cap_applied = False
        cap_value = None
        overall_score = raw_score

    # Deduplicate evidence snippets while preserving order
    unique_evidence: list[EvidenceSnippet] = []
    seen_ev: set[tuple[str, str, str]] = set()
    for ev in evidence:
        key = (ev.source_section, ev.quote, ev.supports_requirement)
        if key not in seen_ev:
            seen_ev.add(key)
            unique_evidence.append(ev)

    # Confidence reflects extraction completeness and evidence backing, not hiring odds.
    completeness_signals = sum(
        [
            bool(cv.summary),
            bool(cv.experience),
            bool(cv.technical_skills),
            bool(cv.education),
        ]
    )
    confidence_level: Literal["low", "medium", "high"]
    if completeness_signals >= 3 and (not met_requirements or len(unique_evidence) >= 2):
        confidence_level = "high"
    elif completeness_signals >= 2:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    explanation = (
        f"Score: {overall_score:.1f}/100 (raw: {raw_score:.1f}/100). "
        f"Met {len(met_requirements)} requirement(s), unmet {len(unmet_requirements)}."
    )

    return MatchResult(
        raw_score=raw_score,
        overall_score=overall_score,
        cap_applied=cap_applied,
        cap_value=cap_value,
        capped_by_requirements=capped_by,
        category_breakdown=category_breakdown,
        met_requirements=met_requirements,
        unmet_requirements=unmet_requirements,
        evidence=unique_evidence,
        explanation=explanation,
        confidence_level=confidence_level,
        output_language=resolved_lang,
        warnings=list(dict.fromkeys(warnings)),
    )
