"""Deterministic offline mock LLM provider for tests and cost-free development."""

import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel

from cvmatch.config import CATEGORY_WEIGHTS
from cvmatch.core.llm.base import (
    LLMClient,
    ModelT,
    validate_json_with_retries,
    wrap_untrusted_data,
)
from cvmatch.core.models import (
    CandidateAdvice,
    CategoryScore,
    CertificationItem,
    ContactInfo,
    CVData,
    EducationItem,
    EvidenceSnippet,
    ExperienceItem,
    JobData,
    LanguageProficiency,
    LanguageRequirement,
    MatchResult,
    PriorityAction,
    ProjectItem,
    RequirementAssessment,
    SectionSuggestion,
)
from cvmatch.core.parsing.signals import (
    detect_injection_warnings,
    detect_language,
    detect_protected_metadata,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
_URL_RE = re.compile(r"https?://[^\s,;]+|(?:github|linkedin)\.com/[^\s,;]+", re.IGNORECASE)
_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|a[nñ]os)", re.IGNORECASE)

_KNOWN_TECH_TERMS: tuple[str, ...] = (
    "Python",
    "FastAPI",
    "Pydantic",
    "Docker",
    "PostgreSQL",
    "SQL",
    "Git",
    "Linux",
    "Streamlit",
    "PyTorch",
    "scikit-learn",
    "pandas",
    "NumPy",
    "Kubernetes",
    "AWS",
    "React",
    "TypeScript",
    "JavaScript",
    "Java",
    "C++",
    "REST",
    "pytest",
    "Redis",
    "CI/CD",
)

_CV_SECTION_ALIASES: dict[str, str] = {
    "summary": "summary",
    "profile": "summary",
    "resumen": "summary",
    "perfil": "summary",
    "perfil profesional": "summary",
    "experience": "experience",
    "work experience": "experience",
    "experiencia": "experience",
    "experiencia laboral": "experience",
    "experiencia profesional": "experience",
    "education": "education",
    "educación": "education",
    "educacion": "education",
    "formación": "education",
    "formacion": "education",
    "skills": "technical_skills",
    "technical skills": "technical_skills",
    "habilidades": "technical_skills",
    "habilidades técnicas": "technical_skills",
    "habilidades tecnicas": "technical_skills",
    "competencias": "technical_skills",
    "soft skills": "soft_skills",
    "habilidades blandas": "soft_skills",
    "languages": "languages",
    "idiomas": "languages",
    "certifications": "certifications",
    "certificaciones": "certifications",
    "projects": "projects",
    "proyectos": "projects",
}

_JOB_SECTION_ALIASES: dict[str, str] = {
    "must-have": "must_have",
    "must have": "must_have",
    "must-have requirements": "must_have",
    "required": "must_have",
    "requirements": "must_have",
    "requisitos obligatorios": "must_have",
    "requisitos mínimos": "must_have",
    "requisitos minimos": "must_have",
    "imprescindible": "must_have",
    "nice-to-have": "nice_to_have",
    "nice to have": "nice_to_have",
    "nice-to-have requirements": "nice_to_have",
    "preferred": "nice_to_have",
    "deseable": "nice_to_have",
    "valorable": "nice_to_have",
    "requisitos valorables": "nice_to_have",
    "responsibilities": "responsibilities",
    "responsabilidades": "responsibilities",
    "funciones": "responsibilities",
    "tech stack": "tech_stack",
    "stack": "tech_stack",
    "tecnologías": "tech_stack",
    "tecnologias": "tech_stack",
    "languages": "languages",
    "idiomas": "languages",
}


def _strip_bullet(line: str) -> str:
    return line.lstrip("-•*· ").strip()


def _extract_present_tech(text: str) -> list[str]:
    found: list[str] = []
    for term in _KNOWN_TECH_TERMS:
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            found.append(term)
    return found


def _split_sections(text: str, aliases: dict[str, str]) -> tuple[list[str], dict[str, list[str]]]:
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        candidate_key = line.rstrip(":").strip().lower()
        if candidate_key in aliases:
            current = aliases[candidate_key]
            sections.setdefault(current, [])
            continue
        if ":" in line:
            prefix, rest = line.split(":", 1)
            prefix_key = prefix.strip().lower()
            if prefix_key in aliases:
                current = aliases[prefix_key]
                sections.setdefault(current, [])
                if rest.strip():
                    sections[current].append(rest.strip())
                continue
        if current is None:
            preamble.append(line)
        else:
            sections[current].append(line)

    return preamble, sections


def _extract_mock_cv(user_data: str) -> CVData:
    """Deterministically parse CVData from structured resume text without hallucinating."""
    preamble, sections = _split_sections(user_data, _CV_SECTION_ALIASES)

    email_match = _EMAIL_RE.search(user_data)
    phone_match = _PHONE_RE.search(user_data)
    urls = list(dict.fromkeys(_URL_RE.findall(user_data)))

    location: str | None = None
    address: str | None = None
    full_name: str | None = None

    for line in preamble:
        lower = line.lower()
        if lower.startswith(("location:", "ubicación:", "ubicacion:", "ciudad:")):
            location = line.split(":", 1)[1].strip() or None
        elif lower.startswith(("address:", "dirección:", "direccion:")):
            address = line.split(":", 1)[1].strip() or None
        elif (
            full_name is None
            and "@" not in line
            and ":" not in line
            and not any(ch.isdigit() for ch in line)
            and 2 <= len(line.split()) <= 4
        ):
            full_name = line

    summary_lines = sections.get("summary", [])
    summary = " ".join(summary_lines) if summary_lines else None

    experience: list[ExperienceItem] = []
    for raw in sections.get("experience", []):
        cleaned = _strip_bullet(raw)
        if not cleaned:
            continue
        role = cleaned.split("|")[0].split("-")[0].strip()[:120] or cleaned[:120]
        experience.append(
            ExperienceItem(
                role=role,
                description=cleaned,
                technologies=_extract_present_tech(cleaned),
            )
        )

    education: list[EducationItem] = []
    for raw in sections.get("education", []):
        cleaned = _strip_bullet(raw)
        if cleaned:
            education.append(EducationItem(degree=cleaned[:140]))

    tech_skills: list[str] = []
    for raw in sections.get("technical_skills", []):
        for part in re.split(r"[,|;/]", _strip_bullet(raw)):
            skill = part.strip()
            if skill and skill not in tech_skills:
                tech_skills.append(skill)

    soft_skills: list[str] = []
    for raw in sections.get("soft_skills", []):
        for part in re.split(r"[,|;/]", _strip_bullet(raw)):
            skill = part.strip()
            if skill and skill not in soft_skills:
                soft_skills.append(skill)

    languages: list[LanguageProficiency] = []
    for raw in sections.get("languages", []):
        for part in re.split(r"[,;]", _strip_bullet(raw)):
            item = part.strip()
            if not item:
                continue
            if "(" in item and ")" in item:
                lang, lvl = item.split("(", 1)
                languages.append(
                    LanguageProficiency(
                        language=lang.strip(), level=lvl.rstrip(")").strip() or None
                    )
                )
            elif "-" in item:
                lang, lvl = item.split("-", 1)
                languages.append(
                    LanguageProficiency(language=lang.strip(), level=lvl.strip() or None)
                )
            else:
                languages.append(LanguageProficiency(language=item))

    certifications = [
        CertificationItem(name=_strip_bullet(raw))
        for raw in sections.get("certifications", [])
        if _strip_bullet(raw)
    ]

    projects = [
        ProjectItem(
            name=_strip_bullet(raw).split(":", 1)[0].strip()[:100],
            description=_strip_bullet(raw),
            technologies=_extract_present_tech(raw),
        )
        for raw in sections.get("projects", [])
        if _strip_bullet(raw)
    ]

    return CVData(
        contact=ContactInfo(
            full_name=full_name,
            email=email_match.group(0) if email_match else None,
            phone=phone_match.group(0).strip() if phone_match else None,
            address=address,
            location=location,
            public_links=urls,
        ),
        protected_metadata=detect_protected_metadata(user_data),
        summary=summary,
        experience=experience,
        education=education,
        technical_skills=tech_skills,
        soft_skills=soft_skills,
        languages=languages,
        certifications=certifications,
        projects=projects,
        detected_language=detect_language(user_data),
        injection_warnings=detect_injection_warnings(user_data),
    )


def _extract_mock_job(user_data: str) -> JobData:
    """Deterministically parse JobData from job posting text without hallucinating."""
    preamble, sections = _split_sections(user_data, _JOB_SECTION_ALIASES)

    title: str | None = None
    company: str | None = None
    location: str | None = None

    work_mode_explicit: str | None = None
    for line in preamble:
        lower = line.lower()
        if lower.startswith(("title:", "role:", "puesto:")):
            title = line.split(":", 1)[1].strip() or None
        elif lower.startswith(("company:", "empresa:")):
            company = line.split(":", 1)[1].strip() or None
        elif lower.startswith(("location:", "ubicación:", "ubicacion:")):
            location = line.split(":", 1)[1].strip() or None
        elif lower.startswith(("work mode:", "modalidad:")):
            work_mode_explicit = line.split(":", 1)[1].strip().lower()
        elif title is None:
            title = line[:120]

    must_have = [
        _strip_bullet(line) for line in sections.get("must_have", []) if _strip_bullet(line)
    ]
    nice_to_have = [
        _strip_bullet(line) for line in sections.get("nice_to_have", []) if _strip_bullet(line)
    ]
    responsibilities = [
        _strip_bullet(line) for line in sections.get("responsibilities", []) if _strip_bullet(line)
    ]

    tech_stack: list[str] = []
    for raw in sections.get("tech_stack", []):
        for part in re.split(r"[,|;/]", _strip_bullet(raw)):
            token = part.strip()
            if token and token not in tech_stack:
                tech_stack.append(token)
    for token in _extract_present_tech(user_data):
        if token not in tech_stack:
            tech_stack.append(token)

    languages: list[LanguageRequirement] = []
    for raw in sections.get("languages", []):
        for part in re.split(r"[,;]", _strip_bullet(raw)):
            item = part.strip()
            if not item:
                continue
            if "(" in item and ")" in item:
                lang, lvl = item.split("(", 1)
                languages.append(
                    LanguageRequirement(
                        language=lang.strip(), level=lvl.rstrip(")").strip() or None
                    )
                )
            else:
                languages.append(LanguageRequirement(language=item))

    years_match = _YEARS_RE.search(user_data)
    min_years = float(years_match.group(1)) if years_match else None

    mode_source = work_mode_explicit if work_mode_explicit is not None else user_data.lower()
    work_mode: Literal["onsite", "hybrid", "remote", "unspecified"] = "unspecified"
    if any(word in mode_source for word in ("hybrid", "híbrido", "hibrido")):
        work_mode = "hybrid"
    elif any(word in mode_source for word in ("remote", "remoto", "teletrabajo")):
        work_mode = "remote"
    elif any(word in mode_source for word in ("onsite", "on-site", "presencial")):
        work_mode = "onsite"

    return JobData(
        title=title or "Untitled Role",
        company=company,
        must_have_requirements=must_have,
        nice_to_have_requirements=nice_to_have,
        responsibilities=responsibilities,
        min_years_experience=min_years,
        languages=languages,
        tech_stack=tech_stack,
        location=location,
        work_mode=work_mode,
        detected_language=detect_language(user_data),
        injection_warnings=detect_injection_warnings(user_data),
    )


class MockLLMClient(LLMClient):
    """Deterministic mock LLM client supporting scripted raw outputs and schema defaults."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        scripted_raw_outputs: list[str] | None = None,
        custom_factories: dict[type[BaseModel], Callable[[str], BaseModel]] | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._scripted_raw_outputs = list(scripted_raw_outputs or [])
        self._custom_factories: dict[type[BaseModel], Callable[[str], BaseModel]] = dict(
            custom_factories or {}
        )
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "mock"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_data: str,
        response_model: type[ModelT],
    ) -> ModelT:
        """Return a deterministic Pydantic-validated model without external calls."""
        wrapped = wrap_untrusted_data(user_data)
        self.calls.append(
            {
                "kind": "structured",
                "system_prompt": system_prompt,
                "wrapped_user_data": wrapped,
                "response_model": response_model.__name__,
            }
        )

        def fetch_raw_json(_attempt: int, _last_error: str | None) -> str:
            if self._scripted_raw_outputs:
                return self._scripted_raw_outputs.pop(0)
            factory = self._custom_factories.get(response_model)
            if factory is not None:
                return factory(user_data).model_dump_json()
            return self._default_model(response_model, user_data).model_dump_json()

        return validate_json_with_retries(
            fetch_raw_json=fetch_raw_json,
            response_model=response_model,
            max_retries=self._max_retries,
        )

    def generate_text(self, *, system_prompt: str, user_data: str) -> str:
        """Return deterministic mock text without external calls."""
        wrapped = wrap_untrusted_data(user_data)
        self.calls.append(
            {
                "kind": "text",
                "system_prompt": system_prompt,
                "wrapped_user_data": wrapped,
            }
        )
        preview = " ".join(user_data.strip().split())[:120]
        return f"[mock] Processed {len(user_data)} chars: {preview}"

    def _default_model(self, response_model: type[ModelT], user_data: str) -> BaseModel:
        """Build deterministic default models for core schemas."""
        warnings = detect_injection_warnings(user_data)
        detected_lang = detect_language(user_data)
        resolved_lang: Literal["es", "en"] = "es" if detected_lang == "es" else "en"

        if response_model is CVData:
            return _extract_mock_cv(user_data)

        if response_model is JobData:
            return _extract_mock_job(user_data)

        if response_model is MatchResult:
            breakdown = [
                CategoryScore(
                    category=category,
                    weight=weight,
                    raw_score=50.0,
                    weighted_score=round(50.0 * weight / 100.0, 2),
                    rationale=f"Mock deterministic baseline for {category}.",
                )
                for category, weight in CATEGORY_WEIGHTS.items()
            ]
            return MatchResult(
                raw_score=50.0,
                overall_score=50.0,
                cap_applied=False,
                category_breakdown=breakdown,
                met_requirements=[
                    RequirementAssessment(
                        requirement="Mock baseline requirement",
                        is_must_have=False,
                        status="partial",
                        evidence_refs=["summary"],
                    )
                ],
                evidence=[
                    EvidenceSnippet(
                        source_section="summary",
                        quote=(user_data.strip()[:120] or "Mock resume snippet"),
                        supports_requirement="Mock baseline requirement",
                    )
                ],
                explanation="Deterministic mock evaluation baseline.",
                confidence_level="low",
                output_language=resolved_lang,
                warnings=warnings,
            )

        if response_model is CandidateAdvice:
            match_result = self._default_model(MatchResult, user_data)
            assert isinstance(match_result, MatchResult)
            return CandidateAdvice(
                match_result=match_result,
                missing_keywords=["mock-keyword"],
                rewrite_suggestions=[
                    SectionSuggestion(
                        section="summary",
                        current_gap="Mock summary gap",
                        suggested_change=(
                            "Align summary with role keywords supported by experience."
                        ),
                        rationale="Deterministic mock suggestion.",
                    )
                ],
                improvement_priorities=[
                    PriorityAction(
                        priority="medium",
                        action="Highlight measurable outcomes in recent experience.",
                        expected_impact="Improves evidence clarity.",
                    )
                ],
                output_language=resolved_lang,
            )

        raise ValueError(f"MockLLMClient has no default factory for {response_model.__name__}")
