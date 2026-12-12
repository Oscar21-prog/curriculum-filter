"""Pydantic models for parsed and anonymized resumes."""

from pydantic import BaseModel, ConfigDict, Field

from cvmatch.core.models.common import DetectedLanguage


class ContactInfo(BaseModel):
    """Personal and contact metadata isolated for deterministic anonymization."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    address: str | None = None
    location: str | None = None
    public_links: list[str] = Field(default_factory=list)


class ProtectedMetadata(BaseModel):
    """Flags for protected attributes detected during parsing/extraction."""

    model_config = ConfigDict(extra="forbid")

    age_or_dob_detected: bool = False
    gender_indicators_detected: bool = False
    nationality_detected: bool = False
    has_photo: bool = False


class ExperienceItem(BaseModel):
    """Structured work experience entry."""

    model_config = ConfigDict(extra="forbid")

    company: str | None = None
    role: str
    start_date: str | None = None
    end_date: str | None = None
    duration_months: int | None = Field(default=None, ge=0)
    description: str = ""
    technologies: list[str] = Field(default_factory=list)


class EducationItem(BaseModel):
    """Structured education entry."""

    model_config = ConfigDict(extra="forbid")

    institution: str | None = None
    degree: str
    field_of_study: str | None = None
    dates: str | None = None


class LanguageProficiency(BaseModel):
    """Spoken or written language with stated proficiency level."""

    model_config = ConfigDict(extra="forbid")

    language: str
    level: str | None = None


class CertificationItem(BaseModel):
    """Professional or academic certification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    issuer: str | None = None
    date: str | None = None


class ProjectItem(BaseModel):
    """Personal, academic, or professional project entry."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    technologies: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)


class CVData(BaseModel):
    """Structured resume representation prior to anonymization."""

    model_config = ConfigDict(extra="forbid")

    contact: ContactInfo = Field(default_factory=ContactInfo)
    protected_metadata: ProtectedMetadata = Field(default_factory=ProtectedMetadata)
    summary: str | None = None
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    languages: list[LanguageProficiency] = Field(default_factory=list)
    certifications: list[CertificationItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    detected_language: DetectedLanguage = "unknown"
    injection_warnings: list[str] = Field(default_factory=list)


class AnonymizationReport(BaseModel):
    """Audit record confirming PII/protected-attribute removal before scoring."""

    model_config = ConfigDict(extra="forbid")

    redacted_categories: list[str] = Field(default_factory=list)
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    redaction_count: int = Field(default=0, ge=0)
    passed: bool = True
    notes: list[str] = Field(default_factory=list)


class AnonymizedCVData(BaseModel):
    """Resume representation with contact and protected metadata stripped."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(pattern=r"^Candidate-\d{3,}$")
    summary: str | None = None
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    languages: list[LanguageProficiency] = Field(default_factory=list)
    certifications: list[CertificationItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    detected_language: DetectedLanguage = "unknown"
    injection_warnings: list[str] = Field(default_factory=list)
    anonymization_report: AnonymizationReport
