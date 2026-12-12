"""Skill normalization, synonym mapping, and CV skill evidence collection."""

import re

from cvmatch.core.models import AnonymizedCVData

_NON_ALNUM_KEEP_PLUS_HASH = re.compile(r"[^a-z0-9\+#\s]+")
_MULTISPACE = re.compile(r"\s+")
_VERSION_SUFFIX_RE = re.compile(r"\s+v?\d+(?:\.\d+)*\+?$")

# Versioned canonical synonym map (normalized surface form -> canonical key).
SKILL_SYNONYMS: dict[str, str] = {
    "js": "javascript",
    "javascript": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "py": "python",
    "python": "python",
    "python 3": "python",
    "python 3 11": "python",
    "python 3 11+": "python",
    "python3": "python",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "psql": "postgresql",
    "sql": "sql",
    "relational databases": "sql",
    "bases de datos relacionales": "sql",
    "mysql": "mysql",
    "sqlite": "sqlite",
    "fastapi": "fastapi",
    "pydantic": "pydantic",
    "pydantic v2": "pydantic",
    "django": "django",
    "flask": "flask",
    "docker": "docker",
    "containers": "docker",
    "containerization": "docker",
    "contenedores": "docker",
    "contenedores docker": "docker",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "ci cd": "cicd",
    "cicd": "cicd",
    "ci/cd": "cicd",
    "github actions": "cicd",
    "git": "git",
    "linux": "linux",
    "rest": "rest api",
    "rest api": "rest api",
    "rest apis": "rest api",
    "restful": "rest api",
    "apis rest": "rest api",
    "api rest": "rest api",
    "pytest": "pytest",
    "unit testing": "pytest",
    "pruebas unitarias": "pytest",
    "mypy": "mypy",
    "ruff": "ruff",
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit learn": "scikitlearn",
    "scikit-learn": "scikitlearn",
    "sklearn": "scikitlearn",
    "pytorch": "pytorch",
    "streamlit": "streamlit",
    "react": "react",
    "reactjs": "react",
    "react js": "react",
    "node": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "redis": "redis",
    "aws": "aws",
    "amazon web services": "aws",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "aprendizaje automatico": "machine learning",
    "nlp": "nlp",
    "natural language processing": "nlp",
    "c++": "c++",
    "cpp": "c++",
}

_KNOWN_CANONICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        canonical,
        re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE),
    )
    for surface, canonical in sorted(
        SKILL_SYNONYMS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)


def normalize_skill_name(raw_skill: str) -> str:
    """Normalize casing, punctuation, and known synonyms to a canonical skill key."""
    lowered = raw_skill.strip().lower()
    if lowered in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[lowered]

    # Strip trailing version qualifiers such as "3.11+" or "v2" before punctuation cleanup.
    without_version = _VERSION_SUFFIX_RE.sub("", lowered).strip()
    if without_version in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[without_version]

    # Collapse punctuation such as dots, slashes, and hyphens cleanly.
    cleaned = without_version.replace(".", "").replace("/", " ").replace("-", " ")
    cleaned = _NON_ALNUM_KEEP_PLUS_HASH.sub(" ", cleaned)
    cleaned = _MULTISPACE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    return SKILL_SYNONYMS.get(cleaned, cleaned)


def extract_canonical_skills_from_text(text: str) -> set[str]:
    """Find known canonical skill tokens explicitly mentioned inside free text."""
    found: set[str] = set()
    normalized_text = text.replace(".", " ").replace("/", " ").replace("-", " ")
    for canonical, pattern in _KNOWN_CANONICAL_PATTERNS:
        if pattern.search(text) or pattern.search(normalized_text):
            found.add(canonical)
    return found


def collect_cv_skill_evidence(cv: AnonymizedCVData) -> dict[str, tuple[str, str]]:
    """Map canonical skill -> (source_section, quote) across non-PII CV fields."""
    evidence: dict[str, tuple[str, str]] = {}

    def _record(raw_item: str, section: str, quote: str) -> None:
        canonical = normalize_skill_name(raw_item)
        if canonical and canonical not in evidence and quote.strip():
            evidence[canonical] = (section, quote.strip())

    for skill in cv.technical_skills:
        _record(skill, "technical_skills", skill)

    for exp in cv.experience:
        quote = exp.description.strip() or exp.role.strip()
        for tech in exp.technologies:
            _record(tech, "experience", quote)
        for canonical in extract_canonical_skills_from_text(quote):
            if canonical not in evidence and quote:
                evidence[canonical] = ("experience", quote)

    for proj in cv.projects:
        quote = proj.description.strip() or proj.name.strip()
        for tech in proj.technologies:
            _record(tech, "projects", quote)
        for canonical in extract_canonical_skills_from_text(quote):
            if canonical not in evidence and quote:
                evidence[canonical] = ("projects", quote)

    if cv.summary:
        for canonical in extract_canonical_skills_from_text(cv.summary):
            if canonical not in evidence:
                evidence[canonical] = ("summary", cv.summary.strip())

    for cert in cv.certifications:
        for canonical in extract_canonical_skills_from_text(cert.name):
            if canonical not in evidence:
                evidence[canonical] = ("certifications", cert.name.strip())

    return evidence
