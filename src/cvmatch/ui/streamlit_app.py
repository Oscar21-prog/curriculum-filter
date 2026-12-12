"""Streamlit UI for Candidate mode and the future Recruiter mode placeholder."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
HUMAN_DECISION_NOTICE = (
    "This tool supports the decision but does not replace it. "
    "The final decision must be made by a person."
)


def _show_requirements(title: str, requirements: list[dict[str, Any]]) -> None:
    """Render met or unmet requirement assessments."""
    st.subheader(title)
    if not requirements:
        st.caption("None reported.")
        return
    for requirement in requirements:
        status = requirement.get("status", "unknown")
        icon = "✅" if status == "met" else "⚠️" if status == "partial" else "❌"
        st.write(f"{icon} **{requirement.get('requirement', '')}** — {status}")


def _show_result(payload: dict[str, Any]) -> None:
    """Render the typed Candidate API response."""
    result = payload["match_result"]
    advice = payload["advice"]
    raw_score = result["raw_score"]
    overall_score = result["overall_score"]
    first, second, third = st.columns(3)
    first.metric("Final score", f"{overall_score:.1f}/100")
    second.metric("Raw score", f"{raw_score:.1f}/100")
    third.metric("Confidence", result["confidence_level"])

    if result["cap_applied"]:
        st.warning(
            "Score capped at "
            f"{result['cap_value']:.1f}/100 because mandatory requirements were unmet. "
            f"Raw score: {raw_score:.1f}/100."
        )
    for warning in result.get("warnings", []):
        st.info(warning)

    st.subheader("Category breakdown")
    st.dataframe(
        [
            {
                "category": item["category"],
                "weight": item["weight"],
                "raw_score": item["raw_score"],
                "weighted_score": item["weighted_score"],
                "rationale": item["rationale"],
            }
            for item in result["category_breakdown"]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Explanation")
    st.write(result["explanation"])

    left, right = st.columns(2)
    with left:
        _show_requirements("Met requirements", result.get("met_requirements", []))
    with right:
        _show_requirements("Unmet requirements", result.get("unmet_requirements", []))

    st.subheader("Evidence quotes")
    if result.get("evidence"):
        for evidence in result["evidence"]:
            st.markdown(
                f"> “{evidence['quote']}”  \n"
                f"`{evidence['source_section']}` — {evidence['supports_requirement']}"
            )
    else:
        st.caption("No verified evidence quotes were returned.")

    st.header("Candidate advice")
    if advice.get("location_note"):
        st.warning(advice["location_note"])
    if advice.get("missing_keywords"):
        st.subheader("Missing keywords")
        st.write(", ".join(advice["missing_keywords"]))
    else:
        st.success("No unsupported job-stack keywords were identified as missing.")

    st.subheader("Rewrite suggestions")
    for suggestion in advice.get("rewrite_suggestions", []):
        with st.expander(suggestion["section"].title()):
            st.write(f"**Current gap:** {suggestion['current_gap']}")
            st.write(f"**Suggested change:** {suggestion['suggested_change']}")
            st.caption(suggestion["rationale"])

    st.subheader("Prioritized improvements")
    for action in advice.get("improvement_priorities", []):
        st.write(f"**{action['priority'].title()}** — {action['action']}")
        st.caption(action["expected_impact"])
    st.caption(advice["disclaimer"])


def _candidate_tab() -> None:
    """Render the Candidate mode form and result."""
    st.header("Candidate mode")
    st.write("Compare one synthetic or local resume with one job posting.")
    resume = st.file_uploader("Resume", type=["pdf", "docx", "txt"], key="candidate_resume")
    job_text = st.text_area("Paste job posting", height=220)
    job_file = st.file_uploader(
        "Or upload a job posting",
        type=["pdf", "docx", "txt"],
        key="candidate_job",
    )
    output_language = st.selectbox(
        "Advice language",
        options=["auto", "es", "en"],
        format_func=lambda value: {"auto": "Auto", "es": "Español", "en": "English"}[value],
    )

    if job_text.strip() and job_file is not None:
        st.warning("Provide pasted job text or a job file, not both.")
    if st.button("Analyze candidate", type="primary"):
        if resume is None:
            st.error("Upload a resume first.")
            return
        if not job_text.strip() and job_file is None:
            st.error("Paste a job posting or upload one.")
            return
        if job_text.strip() and job_file is not None:
            return

        files: dict[str, tuple[str, bytes, str]] = {
            "resume": (
                resume.name,
                resume.getvalue(),
                resume.type or "application/octet-stream",
            )
        }
        data = {"output_language": output_language}
        if job_file is not None:
            files["job_file"] = (
                job_file.name,
                job_file.getvalue(),
                job_file.type or "application/octet-stream",
            )
        else:
            data["job_text"] = job_text

        try:
            response = httpx.post(
                f"{API_BASE_URL.rstrip('/')}/candidate/analyze",
                files=files,
                data=data,
                timeout=120.0,
            )
        except httpx.HTTPError as exc:
            st.error(f"API unavailable: {exc}")
            return
        if response.is_error:
            detail = response.json().get("detail", response.text)
            st.error(f"Candidate analysis failed: {detail}")
            return
        _show_result(response.json())


def main() -> None:
    """Run the two-tab CVMatch UI."""
    st.set_page_config(page_title="CVMatch", page_icon="📄", layout="wide")
    st.title("CVMatch")
    st.caption("Responsible, explainable resume-to-job matching")
    candidate_tab, recruiter_tab = st.tabs(["Candidate", "Recruiter (Phase 5)"])
    with candidate_tab:
        _candidate_tab()
    with recruiter_tab:
        st.header("Recruiter mode — Phase 5 placeholder")
        st.info("Recruiter ranking and anonymization are intentionally reserved for Phase 5.")
        st.warning(HUMAN_DECISION_NOTICE)


if __name__ == "__main__":
    main()
