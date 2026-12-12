"""Unit tests for deterministic Recruiter-mode anonymization."""

from pathlib import Path

from cvmatch.core.anonymization import (
    anonymize_cv,
    anonymized_cv_to_text,
    assign_stable_candidate_ids,
)
from cvmatch.core.extraction import parse_cv
from cvmatch.core.llm import MockLLMClient
from cvmatch.core.models import (
    CertificationItem,
    ContactInfo,
    CVData,
    ExperienceItem,
    ProjectItem,
    ProtectedMetadata,
)
from cvmatch.core.parsing import parse_document

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _sample_cv(name: str = "Ána Java Smith", skill: str = "Java") -> CVData:
    """Build a synthetic CV containing every redaction category."""
    return CVData(
        contact=ContactInfo(
            full_name=name,
            email="ana.smith@example.test",
            phone="+34 600 123 456",
            address="Calle Madrid 12",
            location="Madrid",
            public_links=["https://linkedin.com/in/ana-smith"],
        ),
        protected_metadata=ProtectedMetadata(
            age_or_dob_detected=True,
            gender_indicators_detected=True,
            nationality_detected=True,
            has_photo=True,
        ),
        summary=(
            "ÁNA JAVA SMITH is a Java developer in MADRID. "
            "Email ana.smith@example.test, phone +34 600 123 456. "
            "Age: 29. Nationality: Spanish. Female. "
            "Employment period 2016 - 2020."
        ),
        experience=[
            ExperienceItem(
                company="Example Labs",
                role="Java Developer",
                start_date="2016",
                end_date="2020",
                description=(
                    "Contact Ana Java Smith at ana.smith@example.test or +34 600 123 456. "
                    "Built services in Java and CI/CD."
                ),
                technologies=[skill, "CI/CD"],
            )
        ],
        technical_skills=[skill, "CI/CD"],
        certifications=[
            CertificationItem(
                name="Java Certification",
                issuer="Example Institute",
                date="2020",
            )
        ],
        projects=[
            ProjectItem(
                name="Java service",
                description="GitHub: https://github.com/ana-smith/project",
                technologies=[skill],
                links=["https://ana-smith.example.test"],
            )
        ],
        detected_language="en",
    )


def test_anonymize_cv_redacts_structured_and_free_text_pii() -> None:
    """Email, phone, URLs, names, locations, and protected indicators are removed."""
    cv = _sample_cv()
    anonymized = anonymize_cv(cv)
    text = anonymized_cv_to_text(anonymized)

    assert anonymized.candidate_id == "Candidate-001"
    assert "contact" not in anonymized.model_dump()
    assert "protected_metadata" not in anonymized.model_dump()
    assert "ana.smith@example.test" not in text.casefold()
    assert "+34 600 123 456" not in text
    assert "ana java smith" not in text.casefold()
    assert "madrid" not in text.casefold()
    assert "[REDACTED_EMAIL]" in text
    assert "[REDACTED_PHONE]" in text
    assert "[REDACTED_URL]" in text
    assert "[REDACTED_NAME]" in text
    assert "[REDACTED_LOCATION]" in text
    assert "[REDACTED_AGE]" in text
    assert "[REDACTED_GENDER]" in text
    assert "[REDACTED_NATIONALITY]" in text
    assert anonymized.projects[0].links == ["[REDACTED_URL]"]
    assert anonymized.anonymization_report.redaction_counts["photo"] == 1
    assert anonymized.anonymization_report.redaction_count > 0
    assert cv.contact.email == "ana.smith@example.test"


def test_anonymization_preserves_year_ranges_and_technology_names() -> None:
    """Dates are not phones and a technology matching a name part remains visible."""
    anonymized = anonymize_cv(_sample_cv(name="Java Smith"))
    text = anonymized_cv_to_text(anonymized)

    assert "2016 - 2020" in text
    assert "Java developer" in text
    assert "Java" in anonymized.technical_skills
    assert "CI/CD" in text
    assert "[REDACTED_PHONE]" in text


def test_year_month_date_ranges_are_preserved_and_not_counted_as_phones() -> None:
    """Year-month ranges and current-date words never inflate phone redactions."""
    dates = (
        "2021-05 - 2023-12; 2023-02 - Present; 2024-03 - Actualidad; "
        "05/2021 - 12/2023; 2021/05 to 2023/12; 2022 a presente."
    )
    anonymized = anonymize_cv(
        CVData(
            summary=dates,
            experience=[ExperienceItem(role="Engineer", description=dates)],
        )
    )

    text = anonymized_cv_to_text(anonymized)
    assert "2021-05 - 2023-12" in text
    assert "2023-02 - Present" in text
    assert "2024-03 - Actualidad" in text
    assert "05/2021 - 12/2023" in text
    assert "2021/05 to 2023/12" in text
    assert "2022 a presente" in text
    assert "[REDACTED_PHONE]" not in text
    assert anonymized.anonymization_report.redaction_counts.get("phone", 0) == 0
    assert anonymized.anonymization_report.redaction_count == 0


def test_real_phone_formats_are_still_redacted() -> None:
    """International and grouped phone formats are all redacted."""
    phones = (
        "+34 600 123 456",
        "600-123-456",
        "(600) 123 456",
        "600 12 34 56",
        "+1 415-555-0100",
    )
    anonymized = anonymize_cv(CVData(summary=" | ".join(phones)))
    text = anonymized_cv_to_text(anonymized)

    assert all(phone not in text for phone in phones)
    assert text.count("[REDACTED_PHONE]") == len(phones)
    assert anonymized.anonymization_report.redaction_counts["phone"] == len(phones)


def test_synthetic_resume_dates_survive_anonymization() -> None:
    """Synthetic CV experience dates remain available to recruiter explanations."""
    llm = MockLLMClient()
    expected_dates = {
        "cv_en_backend_strong.txt": ("2023-02 - Present", "2021-01 - 2023-01"),
        "cv_es_backend_mid.txt": ("2024-03 - Actualidad", "2023-01 - 2024-02"),
    }

    for filename, dates in expected_dates.items():
        path = SYNTHETIC_DIR / "resumes" / filename
        document = parse_document(path.read_bytes(), path.name)
        anonymized = anonymize_cv(parse_cv(document, llm))
        text = anonymized_cv_to_text(anonymized)
        assert all(date in text for date in dates)


def test_anonymization_matches_names_and_locations_across_case_and_accents() -> None:
    """Known values are replaced even when free text changes case or accents."""
    cv = _sample_cv(name="Ána María López").model_copy(
        update={
            "contact": ContactInfo(full_name="Ána María López", location="Málaga"),
            "summary": "ana maria lopez works from MALAGA on Java services.",
        }
    )
    text = anonymized_cv_to_text(anonymize_cv(cv))

    assert "ana maria lopez" not in text.casefold()
    assert "malaga" not in text.casefold()
    assert "[REDACTED_NAME]" in text
    assert "[REDACTED_LOCATION]" in text


def test_candidate_ids_are_based_on_anonymized_content_not_names() -> None:
    """Changing names does not change the ID assigned to each professional profile."""
    first = anonymize_cv(_sample_cv(name="First Person", skill="Java"))
    second = anonymize_cv(_sample_cv(name="Second Person", skill="Python"))
    swapped = assign_stable_candidate_ids([second, first])
    original = assign_stable_candidate_ids([first, second])

    original_by_text = {anonymized_cv_to_text(item): item.candidate_id for item in original}
    swapped_by_text = {anonymized_cv_to_text(item): item.candidate_id for item in swapped}
    assert original_by_text == swapped_by_text
