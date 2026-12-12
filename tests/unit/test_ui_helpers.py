"""Offline tests for shared Streamlit display helpers."""

from cvmatch.ui.streamlit_app import _unique_evidence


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
