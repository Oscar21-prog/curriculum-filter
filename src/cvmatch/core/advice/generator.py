"""Deterministic, evidence-grounded advice for Candidate mode."""

from collections.abc import Iterable

from cvmatch.core.matching.scorer import cv_to_stripped_view, resolve_output_language
from cvmatch.core.matching.skills import (
    collect_cv_skill_evidence,
    extract_canonical_skills_from_text,
    normalize_skill_name,
)
from cvmatch.core.models import (
    CandidateAdvice,
    CVData,
    JobData,
    MatchResult,
    OutputLanguage,
    PriorityAction,
    ResolvedLanguage,
    SectionSuggestion,
)

_CANONICAL_DISPLAY_NAMES = {
    "cicd": "CI/CD",
    "c++": "C++",
    "machine learning": "Machine Learning",
    "nodejs": "Node.js",
    "postgresql": "PostgreSQL",
    "rest api": "REST API",
    "scikitlearn": "scikit-learn",
}


def _unique(values: Iterable[str]) -> list[str]:
    """Deduplicate non-empty values while preserving their first spelling."""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _display_skill(canonical: str) -> str:
    """Return a readable English display name for a normalized skill key."""
    if canonical in _CANONICAL_DISPLAY_NAMES:
        return _CANONICAL_DISPLAY_NAMES[canonical]
    return canonical.replace("_", " ").title()


def _job_skill_targets(job: JobData) -> list[tuple[str, str]]:
    """Return (display term, canonical key) pairs requested by the posting."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        canonical = normalize_skill_name(raw)
        if canonical and canonical not in seen:
            seen.add(canonical)
            display = _CANONICAL_DISPLAY_NAMES.get(canonical, raw.strip())
            pairs.append((display, canonical))

    for raw in job.tech_stack:
        add(raw)
    for requirement in [*job.must_have_requirements, *job.nice_to_have_requirements]:
        for canonical in sorted(extract_canonical_skills_from_text(requirement)):
            if canonical not in seen:
                seen.add(canonical)
                pairs.append((_display_skill(canonical), canonical))
    return pairs


def _unsupported_keywords(
    *,
    job: JobData,
    cv: CVData,
    source_text: str,
) -> list[str]:
    """Find job skill terms not evidenced in the resume."""
    stripped = cv_to_stripped_view(cv)
    evidence = collect_cv_skill_evidence(stripped)
    missing: list[str] = []
    for display, canonical in _job_skill_targets(job):
        if canonical not in evidence and display.casefold() not in source_text.casefold():
            missing.append(display)
    return _unique(missing)


def _has_location_gap(job: JobData, match_result: MatchResult, location_evaluated: bool) -> bool:
    """Identify the explicit candidate-mode location limitation."""
    if job.work_mode not in ("onsite", "hybrid") or not location_evaluated:
        return job.work_mode in ("onsite", "hybrid") and any(
            "location not evaluated" in warning.casefold()
            or "ubicación no evaluada" in warning.casefold()
            for warning in match_result.warnings
        )
    return False


def _location_note(language: ResolvedLanguage) -> str:
    """Return the explicit location limitation in the requested language."""
    if language == "es":
        return (
            "Ubicación no evaluada: el puesto es presencial o híbrido, pero la compatibilidad "
            "geográfica no se incluyó en la puntuación. Verifícala manualmente."
        )
    return (
        "Location not evaluated: the job is onsite or hybrid, but geographic compatibility was "
        "not included in the score. Verify it manually."
    )


def _requirement_labels(match_result: MatchResult, status: str) -> list[str]:
    """Return unique requirement labels with the requested assessment status."""
    assessments = (
        match_result.unmet_requirements if status == "unmet" else match_result.met_requirements
    )
    return _unique(
        assessment.requirement
        for assessment in assessments
        if assessment.status == status or (status == "met" and assessment.status == "partial")
    )


def _suggestions(
    *,
    cv: CVData,
    job: JobData,
    missing_keywords: list[str],
    match_result: MatchResult,
    language: ResolvedLanguage,
) -> list[SectionSuggestion]:
    """Create section-specific rewrites using only existing resume evidence."""
    supported_terms = [
        display
        for display, canonical in _job_skill_targets(job)
        if canonical in collect_cv_skill_evidence(cv_to_stripped_view(cv))
    ]
    supported_preview = ", ".join(_unique(supported_terms)[:4])
    unmet = _unique(item.requirement for item in match_result.unmet_requirements[:3])
    suggestions: list[SectionSuggestion] = []

    if cv.summary and supported_preview:
        if language == "es":
            suggestions.append(
                SectionSuggestion(
                    section="summary",
                    current_gap=(
                        "El resumen no prioriza claramente toda la experiencia relevante "
                        "demostrada."
                    ),
                    suggested_change=(
                        f"Reformula el resumen usando la experiencia demostrada en "
                        f"{supported_preview}; "
                        "no añadas tecnologías que no aparezcan en el CV."
                    ),
                    rationale="Los términos están solicitados por el puesto y aparecen en el CV.",
                )
            )
        else:
            suggestions.append(
                SectionSuggestion(
                    section="summary",
                    current_gap=(
                        "The summary does not clearly foreground all demonstrated relevant "
                        "experience."
                    ),
                    suggested_change=(
                        f"Reframe the summary around demonstrated experience with "
                        f"{supported_preview}; "
                        "do not add technologies that are not in the resume."
                    ),
                    rationale="These terms are requested by the job and appear in the resume.",
                )
            )

    if cv.experience and (supported_preview or unmet):
        gap_text = ", ".join(unmet) if unmet else supported_preview
        if language == "es":
            suggestions.append(
                SectionSuggestion(
                    section="experience",
                    current_gap=(
                        f"Los logros podrían conectarse más explícitamente con: {gap_text}."
                    ),
                    suggested_change=(
                        "Reescribe los logros existentes con verbos y términos del puesto, "
                        "conservando "
                        "solo responsabilidades y tecnologías que ya estén evidenciadas."
                    ),
                    rationale=(
                        "La recomendación usa responsabilidades y requisitos del anuncio como "
                        "lenguaje de alineación."
                    ),
                )
            )
        else:
            suggestions.append(
                SectionSuggestion(
                    section="experience",
                    current_gap=(
                        f"Existing achievements could connect more explicitly to: {gap_text}."
                    ),
                    suggested_change=(
                        "Rewrite existing achievements with the job's verbs and terminology, "
                        "keeping "
                        "only responsibilities and technologies already evidenced."
                    ),
                    rationale=(
                        "The recommendation uses the posting's responsibilities and requirements "
                        "as alignment language."
                    ),
                )
            )

    if cv.technical_skills or missing_keywords:
        missing_preview = ", ".join(missing_keywords[:5]) or "the job's explicit terms"
        if language == "es":
            suggestions.append(
                SectionSuggestion(
                    section="skills",
                    current_gap=(
                        f"Faltan o no están evidenciadas estas palabras clave: {missing_preview}."
                    ),
                    suggested_change=(
                        "Añade una palabra clave solo si tienes experiencia real que puedas "
                        "respaldar; "
                        "si no, déjala como brecha de aprendizaje y no la presentes como habilidad."
                    ),
                    rationale=(
                        "La lista compara el stack del puesto con evidencia explícita del CV."
                    ),
                )
            )
        else:
            suggestions.append(
                SectionSuggestion(
                    section="skills",
                    current_gap=(
                        f"These job keywords are missing or unsupported: {missing_preview}."
                    ),
                    suggested_change=(
                        "Add a keyword only if you have real experience to support it; "
                        "otherwise keep "
                        "it as a learning gap and do not present it as a skill."
                    ),
                    rationale="The list compares the job stack with explicit resume evidence.",
                )
            )

    if cv.projects:
        if language == "es":
            suggestions.append(
                SectionSuggestion(
                    section="projects",
                    current_gap=(
                        "Los proyectos existentes podrían mostrar mejor su relación con las "
                        "responsabilidades del puesto."
                    ),
                    suggested_change=(
                        "Prioriza en cada proyecto los resultados y tecnologías que ya aparecen "
                        "en el CV y "
                        "que coinciden con el anuncio."
                    ),
                    rationale=(
                        "La sugerencia reorganiza evidencia existente sin crear proyectos o "
                        "logros nuevos."
                    ),
                )
            )
        else:
            suggestions.append(
                SectionSuggestion(
                    section="projects",
                    current_gap=(
                        "Existing projects could show their connection to the job responsibilities "
                        "more clearly."
                    ),
                    suggested_change=(
                        "Lead each project with the outcomes and technologies already in the "
                        "resume that "
                        "match the posting."
                    ),
                    rationale=(
                        "The suggestion reorganizes existing evidence without creating projects "
                        "or achievements."
                    ),
                )
            )

    if cv.education and any(
        "degree" in item.requirement.casefold() for item in match_result.unmet_requirements
    ):
        if language == "es":
            suggestions.append(
                SectionSuggestion(
                    section="education",
                    current_gap="El requisito educativo no quedó respaldado de forma suficiente.",
                    suggested_change=(
                        "Aclara únicamente el título, área e institución que ya figuran en tu CV."
                    ),
                    rationale=(
                        "La sección debe reflejar exactamente la educación existente, sin "
                        "equivalencias inventadas."
                    ),
                )
            )
        else:
            suggestions.append(
                SectionSuggestion(
                    section="education",
                    current_gap="The education requirement was not sufficiently supported.",
                    suggested_change=(
                        "Clarify only the degree, field, and institution already present in the "
                        "resume."
                    ),
                    rationale=(
                        "The section must reflect existing education exactly, without invented "
                        "equivalencies."
                    ),
                )
            )

    return suggestions[:6]


def _priorities(
    *,
    match_result: MatchResult,
    missing_keywords: list[str],
    language: ResolvedLanguage,
    location_note: str | None,
) -> list[PriorityAction]:
    """Create prioritized, honest next actions from the result's gaps."""
    actions: list[PriorityAction] = []
    unmet_must = _unique(
        item.requirement for item in match_result.unmet_requirements if item.is_must_have
    )
    if unmet_must:
        if language == "es":
            action = (
                "Verifica o desarrolla evidencia real para los requisitos obligatorios: "
                f"{', '.join(unmet_must[:3])}. No los declares sin respaldo."
            )
            impact = (
                "Puede eliminar la principal brecha del puesto, pero no sustituye experiencia real."
            )
        else:
            action = (
                "Verify or build real evidence for the mandatory requirements: "
                f"{', '.join(unmet_must[:3])}. Do not claim them without support."
            )
            impact = "May address the main job gap, but cannot substitute for real experience."
        actions.append(PriorityAction(priority="high", action=action, expected_impact=impact))

    if location_note:
        if language == "es":
            actions.append(
                PriorityAction(
                    priority="high",
                    action=(
                        "Confirma manualmente la compatibilidad geográfica y el régimen "
                        "presencial/híbrido."
                    ),
                    expected_impact=(
                        "Evita una decisión basada en una ubicación que el sistema no evaluó."
                    ),
                )
            )
        else:
            actions.append(
                PriorityAction(
                    priority="high",
                    action=(
                        "Manually confirm geographic compatibility and the onsite/hybrid "
                        "arrangement."
                    ),
                    expected_impact=(
                        "Avoids a decision based on a location the system did not evaluate."
                    ),
                )
            )

    if missing_keywords:
        if language == "es":
            action = (
                "Comprueba las palabras clave ausentes y añade solo las que puedas demostrar: "
                f"{', '.join(missing_keywords[:5])}."
            )
            impact = "Mejora la precisión del CV sin convertir una brecha en una afirmación falsa."
        else:
            action = (
                "Check the missing keywords and add only those you can demonstrate: "
                f"{', '.join(missing_keywords[:5])}."
            )
            impact = "Improves resume precision without turning a gap into a false claim."
        actions.append(PriorityAction(priority="medium", action=action, expected_impact=impact))

    if not actions:
        if language == "es":
            actions.append(
                PriorityAction(
                    priority="low",
                    action=(
                        "Conserva las afirmaciones respaldadas y adapta el orden de las secciones "
                        "al puesto."
                    ),
                    expected_impact="Mejora la claridad sin añadir experiencia no demostrada.",
                )
            )
        else:
            actions.append(
                PriorityAction(
                    priority="low",
                    action="Keep supported claims and order the sections around the target role.",
                    expected_impact="Improves clarity without adding unsupported experience.",
                )
            )
    return actions[:5]


def generate_candidate_advice(
    cv: CVData,
    job: JobData,
    match_result: MatchResult,
    *,
    source_text: str,
    output_language: OutputLanguage = "auto",
    location_evaluated: bool = True,
) -> CandidateAdvice:
    """Generate validated, grounded Candidate-mode advice without inventing experience."""
    stripped = cv_to_stripped_view(cv)
    language = resolve_output_language(
        output_language,
        job=job,
        cv=stripped,
        prefer_cv=True,
    )
    missing_keywords = _unsupported_keywords(job=job, cv=cv, source_text=source_text)
    location_note = (
        _location_note(language)
        if _has_location_gap(job, match_result, location_evaluated)
        else None
    )
    disclaimer = (
        "Este consejo ayuda a adaptar honestamente el CV y no garantiza la selección."
        if language == "es"
        else "This advice supports honest resume tailoring and does not guarantee selection."
    )
    return CandidateAdvice(
        match_result=match_result.model_copy(update={"output_language": language}),
        missing_keywords=missing_keywords,
        rewrite_suggestions=_suggestions(
            cv=cv,
            job=job,
            missing_keywords=missing_keywords,
            match_result=match_result,
            language=language,
        ),
        improvement_priorities=_priorities(
            match_result=match_result,
            missing_keywords=missing_keywords,
            language=language,
            location_note=location_note,
        ),
        output_language=language,
        location_note=location_note,
        disclaimer=disclaimer,
    )
