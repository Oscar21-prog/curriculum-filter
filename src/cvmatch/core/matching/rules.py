"""Deterministic hard rules for experience, education, languages, and requirements."""

import re

from cvmatch.core.matching.embeddings import EmbeddingClient, cosine_similarity
from cvmatch.core.matching.skills import (
    extract_canonical_skills_from_text,
    normalize_skill_name,
)
from cvmatch.core.models import (
    AnonymizedCVData,
    EvidenceSnippet,
    JobData,
    RequirementAssessment,
)

DEFAULT_REFERENCE_YEAR_MONTH: tuple[int, int] = (2026, 12)

_DATE_RANGE_RE = re.compile(
    r"(\d{4})(?:-(\d{1,2}))?\s*[-–to]+\s*(\d{4}|present|actualidad|current|now|hoy)(?:-(\d{1,2}))?",
    re.IGNORECASE,
)
_EXPLICIT_YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\+?\s*(?:years?|a[nñ]os)(?:\s+of\s+experience|\s+de\s+experiencia)?",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(
    r"\b(bachelor|bsc|bs|master|msc|ms|phd|doctorate|degree|university|grado|ingenier[ií]a|"
    r"ingeniero|licenciatura|diplomatura|m[aá]ster)\b",
    re.IGNORECASE,
)
_OR_CONNECTOR_RE = re.compile(r"\b(or|o)\b|/", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "con",
        "de",
        "del",
        "el",
        "en",
        "for",
        "in",
        "la",
        "las",
        "los",
        "of",
        "on",
        "or",
        "para",
        "por",
        "the",
        "to",
        "un",
        "una",
        "with",
        "y",
    }
)

_LANGUAGE_ALIASES: dict[str, str] = {
    "english": "english",
    "ingles": "english",
    "inglés": "english",
    "spanish": "spanish",
    "espanol": "spanish",
    "español": "spanish",
    "castellano": "spanish",
    "french": "french",
    "frances": "french",
    "francés": "french",
    "german": "german",
    "aleman": "german",
    "alemán": "german",
    "portuguese": "portuguese",
    "portugues": "portuguese",
    "portugués": "portuguese",
}

_LANGUAGE_LEVELS: dict[str, int] = {
    "a1": 1,
    "basic": 2,
    "basico": 2,
    "básico": 2,
    "a2": 2,
    "intermediate": 3,
    "intermedio": 3,
    "b1": 3,
    "upper-intermediate": 4,
    "b2": 4,
    "advanced": 5,
    "avanzado": 5,
    "fluent": 5,
    "fluido": 5,
    "c1": 5,
    "c2": 6,
    "native": 6,
    "nativo": 6,
    "nativa": 6,
    "bilingual": 6,
    "bilingue": 6,
    "bilingüe": 6,
}


def normalize_language_name(raw_lang: str) -> str:
    """Normalize Spanish/English language names to canonical English lowercase."""
    cleaned = raw_lang.strip().lower()
    return _LANGUAGE_ALIASES.get(cleaned, cleaned)


def parse_language_level(raw_level: str | None) -> int | None:
    """Map CEFR or descriptive proficiency label to an ordinal rank 1..6."""
    if not raw_level:
        return None
    cleaned = raw_lang_token(raw_level)
    for key, rank in _LANGUAGE_LEVELS.items():
        if key in cleaned:
            return rank
    return None


def raw_lang_token(text: str) -> str:
    """Lowercase helper for language level matching."""
    return " ".join(text.strip().lower().split())


def _months_from_date_text(
    text: str,
    reference_ym: tuple[int, int] = DEFAULT_REFERENCE_YEAR_MONTH,
) -> int:
    match = _DATE_RANGE_RE.search(text)
    if not match:
        return 0
    start_year = int(match.group(1))
    start_month = int(match.group(2)) if match.group(2) else 1
    end_token = match.group(3).lower()
    if end_token in {"present", "actualidad", "current", "now", "hoy"}:
        end_year, end_month = reference_ym
    else:
        end_year = int(end_token)
        end_month = int(match.group(4)) if match.group(4) else 12
    months = (end_year - start_year) * 12 + (end_month - start_month)
    return max(0, months)


def estimate_experience_years(
    cv: AnonymizedCVData,
    *,
    reference_ym: tuple[int, int] = DEFAULT_REFERENCE_YEAR_MONTH,
) -> tuple[float, str | None]:
    """Estimate total years of experience and return supporting quote if available."""
    total_months = 0
    quote_source: str | None = None

    for exp in cv.experience:
        candidate_quote = exp.description.strip() or exp.role.strip()
        if exp.duration_months is not None:
            total_months += exp.duration_months
            if quote_source is None and candidate_quote:
                quote_source = candidate_quote
            continue

        joined_dates = " - ".join(part for part in (exp.start_date, exp.end_date) if part)
        months = _months_from_date_text(joined_dates) if joined_dates else 0
        if months == 0:
            months = _months_from_date_text(
                f"{exp.role} {exp.description}", reference_ym=reference_ym
            )
        total_months += months
        if quote_source is None and candidate_quote:
            quote_source = candidate_quote

    if total_months > 0:
        return round(total_months / 12.0, 2), quote_source

    if cv.summary:
        summary_match = _EXPLICIT_YEARS_RE.search(cv.summary)
        if summary_match:
            return float(summary_match.group(1)), cv.summary.strip()

    return 0.0, quote_source


def collect_cv_text_segments(cv: AnonymizedCVData) -> list[tuple[str, str]]:
    """Return (section, text) pairs from non-PII resume sections for evidence matching."""
    segments: list[tuple[str, str]] = []
    if cv.summary and cv.summary.strip():
        segments.append(("summary", cv.summary.strip()))
    for exp in cv.experience:
        text = exp.description.strip() or exp.role.strip()
        if text:
            segments.append(("experience", text))
    for proj in cv.projects:
        text = proj.description.strip() or proj.name.strip()
        if text:
            segments.append(("projects", text))
    for edu in cv.education:
        parts = [p for p in (edu.degree, edu.field_of_study, edu.institution) if p]
        if parts:
            segments.append(("education", " | ".join(parts)))
    for cert in cv.certifications:
        if cert.name.strip():
            segments.append(("certifications", cert.name.strip()))
    if cv.technical_skills:
        segments.append(("technical_skills", ", ".join(cv.technical_skills)))
    return segments


def _keyword_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9\+#áéíóúñ]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}


def evaluate_languages(
    cv: AnonymizedCVData,
    job: JobData,
) -> tuple[list[RequirementAssessment], list[EvidenceSnippet], float]:
    """Evaluate JobData language requirements against AnonymizedCVData.languages."""
    if not job.languages:
        return [], [], 100.0

    cv_langs: dict[str, tuple[str | None, str]] = {}
    for item in cv.languages:
        canonical = normalize_language_name(item.language)
        raw_repr = f"{item.language} ({item.level})" if item.level else item.language
        cv_langs[canonical] = (item.level, raw_repr)

    assessments: list[RequirementAssessment] = []
    evidence: list[EvidenceSnippet] = []
    total_points = 0.0

    for req in job.languages:
        req_label = f"{req.language} ({req.level})" if req.level else req.language
        canonical_req = normalize_language_name(req.language)
        cv_entry = cv_langs.get(canonical_req)

        if cv_entry is None:
            assessments.append(
                RequirementAssessment(
                    requirement=req_label,
                    is_must_have=req.mandatory,
                    status="unmet",
                )
            )
            continue

        cv_level_str, quote_text = cv_entry
        req_rank = parse_language_level(req.level)
        cv_rank = parse_language_level(cv_level_str)

        if req_rank is None or (cv_rank is not None and cv_rank >= req_rank):
            status = "met"
            total_points += 1.0
        elif cv_rank is None:
            status = "partial"
            total_points += 0.6
        else:
            status = "unmet"

        assessments.append(
            RequirementAssessment(
                requirement=req_label,
                is_must_have=req.mandatory,
                status=status,
                evidence_refs=["languages"] if status != "unmet" else [],
            )
        )
        if status != "unmet":
            evidence.append(
                EvidenceSnippet(
                    source_section="languages",
                    quote=quote_text,
                    supports_requirement=req_label,
                )
            )

    score = round((total_points / len(job.languages)) * 100.0, 2)
    return assessments, evidence, score


def evaluate_requirement(
    requirement: str,
    *,
    is_must_have: bool,
    cv: AnonymizedCVData,
    skill_evidence: dict[str, tuple[str, str]],
    segments: list[tuple[str, str]],
    embedding_client: EmbeddingClient,
) -> tuple[RequirementAssessment, EvidenceSnippet | None]:
    """Evaluate a single must-have or nice-to-have requirement deterministically."""
    # 1. Years-of-experience rule
    years_match = _EXPLICIT_YEARS_RE.search(requirement)
    if years_match:
        required_years = float(years_match.group(1))
        estimated_years, exp_quote = estimate_experience_years(cv)
        if estimated_years >= required_years and exp_quote:
            return (
                RequirementAssessment(
                    requirement=requirement,
                    is_must_have=is_must_have,
                    status="met",
                    evidence_refs=["experience"],
                ),
                EvidenceSnippet(
                    source_section="experience",
                    quote=exp_quote,
                    supports_requirement=requirement,
                ),
            )
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="unmet",
            ),
            None,
        )

    # 2. Degree / education rule
    if _DEGREE_RE.search(requirement):
        req_lower = requirement.lower()
        needs_masters = any(tok in req_lower for tok in ("master", "msc", "máster"))
        needs_phd = any(tok in req_lower for tok in ("phd", "doctor"))
        for edu in cv.education:
            deg_text = " ".join(p for p in (edu.degree, edu.field_of_study, edu.institution) if p)
            deg_lower = deg_text.lower()
            if needs_phd and not any(tok in deg_lower for tok in ("phd", "doctor")):
                continue
            if needs_masters and not any(
                tok in deg_lower for tok in ("master", "msc", "máster", "phd", "doctor")
            ):
                continue
            if deg_text.strip():
                return (
                    RequirementAssessment(
                        requirement=requirement,
                        is_must_have=is_must_have,
                        status="met",
                        evidence_refs=["education"],
                    ),
                    EvidenceSnippet(
                        source_section="education",
                        quote=edu.degree.strip(),
                        supports_requirement=requirement,
                    ),
                )
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="unmet",
            ),
            None,
        )

    # 3. Canonical technical skill check
    req_skills = extract_canonical_skills_from_text(requirement)
    if req_skills:
        matched_skills = [s for s in sorted(req_skills) if s in skill_evidence]
        is_disjunction = bool(_OR_CONNECTOR_RE.search(requirement))
        if matched_skills and (is_disjunction or len(matched_skills) == len(req_skills)):
            section, quote = skill_evidence[matched_skills[0]]
            return (
                RequirementAssessment(
                    requirement=requirement,
                    is_must_have=is_must_have,
                    status="met",
                    evidence_refs=[section],
                ),
                EvidenceSnippet(
                    source_section=section,
                    quote=quote,
                    supports_requirement=requirement,
                ),
            )
        if matched_skills:
            section, quote = skill_evidence[matched_skills[0]]
            return (
                RequirementAssessment(
                    requirement=requirement,
                    is_must_have=is_must_have,
                    status="partial",
                    evidence_refs=[section],
                ),
                EvidenceSnippet(
                    source_section=section,
                    quote=quote,
                    supports_requirement=requirement,
                ),
            )
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="unmet",
            ),
            None,
        )

    # 4. General keyword + semantic segment match (only for non-skill prose requirements)
    if not segments:
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="unmet",
            ),
            None,
        )

    req_tokens = _keyword_tokens(requirement)
    req_vec = embedding_client.embed_texts([requirement])[0]
    seg_vecs = embedding_client.embed_texts([text for _, text in segments])

    best_score = 0.0
    best_segment: tuple[str, str] | None = None
    for (section, text), seg_vec in zip(segments, seg_vecs, strict=True):
        seg_tokens = _keyword_tokens(text)
        overlap = len(req_tokens & seg_tokens) / max(1, len(req_tokens))
        sim = cosine_similarity(req_vec, seg_vec)
        combined = 0.6 * overlap + 0.4 * sim
        if combined > best_score:
            best_score = combined
            best_segment = (section, text)

    if best_score >= 0.45 and best_segment is not None:
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="met",
                evidence_refs=[best_segment[0]],
            ),
            EvidenceSnippet(
                source_section=best_segment[0],
                quote=best_segment[1],
                supports_requirement=requirement,
            ),
        )
    if best_score >= 0.25 and best_segment is not None:
        return (
            RequirementAssessment(
                requirement=requirement,
                is_must_have=is_must_have,
                status="partial",
                evidence_refs=[best_segment[0]],
            ),
            EvidenceSnippet(
                source_section=best_segment[0],
                quote=best_segment[1],
                supports_requirement=requirement,
            ),
        )

    return (
        RequirementAssessment(
            requirement=requirement,
            is_must_have=is_must_have,
            status="unmet",
        ),
        None,
    )


def build_job_skill_targets(job: JobData) -> list[str]:
    """Collect normalized target technologies from job tech_stack and requirements."""
    seen: set[str] = set()
    targets: list[str] = []
    for raw in job.tech_stack:
        canonical = normalize_skill_name(raw)
        if canonical and canonical not in seen:
            seen.add(canonical)
            targets.append(canonical)
    if not targets:
        combined = " ".join([*job.must_have_requirements, *job.responsibilities])
        for canonical in sorted(extract_canonical_skills_from_text(combined)):
            if canonical not in seen:
                seen.add(canonical)
                targets.append(canonical)
    return targets
