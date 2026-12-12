"""Offline tests for shared Streamlit display helpers."""

from cvmatch.ui.streamlit_app import _cap_notice, _readable_error, _unique_evidence


def test_evidence_display_deduplicates_same_section_and_quote() -> None:
    """Repeated evidence is rendered once while distinct requirements remain visible."""
    evidence = [
        {
            "source_section": "experience",
            "quote": "Built Python APIs",
            "supports_requirement": "Python",
        },
        {
            "source_section": "experience",
            "quote": "Built Python APIs",
            "supports_requirement": "FastAPI",
        },
        {
            "source_section": "skills",
            "quote": "Built Python APIs",
            "supports_requirement": "Python",
        },
    ]

    unique = _unique_evidence(evidence)

    assert len(unique) == 2
    assert unique[0]["source_section"] == "experience"
    assert unique[1]["source_section"] == "skills"


def test_cap_notice_distinguishes_binding_and_non_binding_caps() -> None:
    """The UI explains whether a triggered cap changed the final score."""
    binding = {"raw_score": 82.0, "cap_value": 60.0}
    non_binding = {"raw_score": 42.0, "cap_value": 60.0}

    assert _cap_notice(binding).startswith("Score capped at 60.0/100")
    assert "Cap triggered but not binding" in _cap_notice(non_binding)
    assert "raw score 42.0 is already below 60.0" in _cap_notice(non_binding)


def test_error_display_maps_codes_and_names_corrupt_job_files() -> None:
    """The UI shows readable messages instead of raw API dictionaries."""
    codes = (
        "corrupted_document",
        "empty_document",
        "encrypted_document",
        "unsupported_file_type",
        "file_too_large",
        "page_limit_exceeded",
    )
    for code in codes:
        message = _readable_error({"code": code}, filename="resume.pdf")
        assert code not in message
        assert "{" not in message

    assert (
        _readable_error({"code": "corrupted_document"}, filename="job.pdf", job=True)
        == "The job posting could not be read (corrupted PDF). Upload a valid file."
    )
