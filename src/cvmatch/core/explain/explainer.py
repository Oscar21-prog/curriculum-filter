"""Evidence-backed match explanation with strict substring quote verification."""

import re

from cvmatch.core.llm.base import LLMClient, LLMError
from cvmatch.core.matching.scorer import resolve_output_language
from cvmatch.core.models import (
    AnonymizedCVData,
    EvidenceSnippet,
    JobData,
    MatchResult,
    OutputLanguage,
    RequirementAssessment,
    ResolvedLanguage,
)

_WHITESPACE_RE = re.compile(r"\s+")

_EXPLAIN_SYSTEM_PROMPT = """\
You are explaining a resume-to-job match score strictly from verified anonymized data.
Rules:
1. Do NOT invent scores, requirements, skills, or quotes.
2. Only reference the provided score, met/unmet lists, and verified evidence snippets.
3. Write concise, objective prose in the requested output language (`es` or `en`).
"""


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def is_verifiable_quote(quote: str, source_text: str) -> bool:
    """Return True iff quote is a non-empty substring of source_text (whitespace-normalized)."""
    norm_quote = _normalize_ws(quote)
    norm_source = _normalize_ws(source_text)
    if not norm_quote or not norm_source:
        return False
    return norm_quote.lower() in norm_source.lower()


def _format_deterministic_explanation(
    *,
    job: JobData,
    raw_score: float,
    overall_score: float,
    cap_applied: bool,
    cap_value: float | None,
    capped_by: list[str],
    met: list[RequirementAssessment],
    unmet: list[RequirementAssessment],
    evidence: list[EvidenceSnippet],
    confidence_level: str,
    lang: ResolvedLanguage,
) -> str:
    """Build a deterministic bilingual (ES/EN) explanation citing verified quotes."""
    evidence_preview = "; ".join(f'[{ev.source_section}] "{ev.quote[:120]}"' for ev in evidence[:3])
    met_preview = ", ".join(
        f"{a.requirement} [{'parcial' if lang == 'es' else 'partial'}]"
        if a.status == "partial"
        else a.requirement
        for a in met[:4]
    )
    unmet_preview = ", ".join(a.requirement for a in unmet[:4])

    if lang == "es":
        parts = [
            f"Evaluación para '{job.title}': puntuación final {overall_score:.1f}/100 "
            f"(puntuación bruta ponderada: {raw_score:.1f}/100)."
        ]
        if cap_applied and cap_value is not None:
            if raw_score > cap_value:
                parts.append(
                    f"Se aplicó el límite máximo de {cap_value:.1f}/100 por incumplimiento de "
                    f"requisito(s) obligatorio(s): {', '.join(capped_by)}."
                )
            else:
                parts.append(
                    f"Límite por requisito obligatorio ({cap_value:.1f}/100) activo por: "
                    f"{', '.join(capped_by)} (la puntuación bruta {raw_score:.1f}/100 ya es "
                    "inferior al límite)."
                )
        if met_preview:
            parts.append(f"Requisitos cubiertos o parciales: {met_preview}.")
        if unmet_preview:
            parts.append(f"Brechas detectadas: {unmet_preview}.")
        if evidence_preview:
            parts.append(f"Evidencia verificada en el CV: {evidence_preview}.")
        parts.append(
            f"Nivel de confianza en la evidencia: {confidence_level} "
            "(refleja completitud de datos, no probabilidad de contratación)."
        )
        return " ".join(parts)

    parts = [
        f"Assessment for '{job.title}': overall score {overall_score:.1f}/100 "
        f"(raw weighted score: {raw_score:.1f}/100)."
    ]
    if cap_applied and cap_value is not None:
        if raw_score > cap_value:
            parts.append(
                f"Score was capped at {cap_value:.1f}/100 due to unmet mandatory requirement(s): "
                f"{', '.join(capped_by)}."
            )
        else:
            parts.append(
                f"Mandatory requirement cap ({cap_value:.1f}/100) is active due to unmet "
                f"requirement(s): {', '.join(capped_by)} "
                f"(raw score {raw_score:.1f}/100 is already below the cap)."
            )
    if met_preview:
        parts.append(f"Met or partially met requirements: {met_preview}.")
    if unmet_preview:
        parts.append(f"Unmet gaps: {unmet_preview}.")
    if evidence_preview:
        parts.append(f"Verified resume evidence: {evidence_preview}.")
    parts.append(
        f"Evidence confidence level: {confidence_level} "
        "(reflects extraction completeness, not hiring probability)."
    )
    return " ".join(parts)


def explain_match(
    cv: AnonymizedCVData,
    job: JobData,
    match_result: MatchResult,
    *,
    source_text: str,
    output_language: OutputLanguage = "auto",
    prefer_cv_language: bool = False,
    llm_client: LLMClient | None = None,
) -> MatchResult:
    """Produce a language-aligned MatchResult with strictly substring-verified quotes."""
    if not isinstance(cv, AnonymizedCVData):
        raise TypeError("explain_match requires AnonymizedCVData; raw CVData is forbidden.")
    resolved_lang = resolve_output_language(
        output_language, job=job, cv=cv, prefer_cv=prefer_cv_language
    )

    verified_evidence: list[EvidenceSnippet] = []
    dropped_quotes = 0
    for snippet in match_result.evidence:
        if is_verifiable_quote(snippet.quote, source_text):
            verified_evidence.append(snippet)
        else:
            dropped_quotes += 1

    warnings = list(match_result.warnings)
    if dropped_quotes > 0:
        warnings.append(
            f"Dropped {dropped_quotes} unverified evidence snippet(s) not found in source text."
        )

    met = list(match_result.met_requirements)
    unmet = list(match_result.unmet_requirements)

    # Maintain MatchResult invariant: met_requirements cannot exist without verified evidence.
    if met and not verified_evidence:
        demoted = [
            item.model_copy(update={"status": "uncertain", "evidence_refs": []}) for item in met
        ]
        unmet.extend(demoted)
        met = []
        warnings.append(
            "No met requirement could be backed by verifiable source-text quotes; "
            "marked as uncertain."
        )

    explanation = _format_deterministic_explanation(
        job=job,
        raw_score=match_result.raw_score,
        overall_score=match_result.overall_score,
        cap_applied=match_result.cap_applied,
        cap_value=match_result.cap_value,
        capped_by=match_result.capped_by_requirements,
        met=met,
        unmet=unmet,
        evidence=verified_evidence,
        confidence_level=match_result.confidence_level,
        lang=resolved_lang,
    )

    if llm_client is not None and llm_client.provider_name != "mock":
        summary_payload = (
            f"Language: {resolved_lang}\n"
            f"Job: {job.title}\n"
            f"Overall: {match_result.overall_score:.1f}/100 (raw {match_result.raw_score:.1f})\n"
            f"Cap applied: {match_result.cap_applied} ({match_result.capped_by_requirements})\n"
            f"Met: {[a.requirement for a in met]}\n"
            f"Unmet: {[a.requirement for a in unmet]}\n"
            f"Verified quotes: {[ev.quote for ev in verified_evidence[:5]]}"
        )
        try:
            llm_text = llm_client.generate_text(
                system_prompt=_EXPLAIN_SYSTEM_PROMPT,
                user_data=summary_payload,
            ).strip()
            if llm_text:
                explanation = llm_text
        except LLMError:
            warnings.append("LLM explanation unavailable; deterministic explanation returned.")

    return match_result.model_copy(
        update={
            "met_requirements": met,
            "unmet_requirements": unmet,
            "evidence": verified_evidence,
            "explanation": explanation,
            "output_language": resolved_lang,
            "warnings": list(dict.fromkeys(warnings)),
        }
    )
