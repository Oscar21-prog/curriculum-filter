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
_ERROR_MESSAGES = {
    "corrupted_document": "The document is corrupted. Upload a valid file.",
    "empty_document": "The file is empty. Upload a non-empty PDF, DOCX, or TXT file.",
    "encrypted_document": (
        "The document is encrypted or password-protected. Upload an unencrypted file."
    ),
    "unsupported_file_type": "Unsupported file type. Use PDF, DOCX, or TXT.",
    "file_too_large": "The file is too large for the configured limit.",
    "page_limit_exceeded": "The document exceeds the configured page limit.",
    "total_size_too_large": "The total resume batch size is too large.",
    "analysis_error": "The resume could not be analyzed and was not ranked.",
    "no_valid_resumes": "No resume could be parsed and analyzed.",
}


def _readable_error(
    detail: Any,
    *,
    filename: str | None = None,
    job: bool = False,
) -> str:
    """Convert API error payloads into concise user-facing text without raw dicts."""
    code = str(detail.get("code", "unknown_error")) if isinstance(detail, dict) else "unknown_error"
    if job and code == "corrupted_document":
        extension = filename.rsplit(".", 1)[-1].upper() if filename and "." in filename else "file"
        return f"The job posting could not be read (corrupted {extension}). Upload a valid file."
    message = _ERROR_MESSAGES.get(
        code, "The document could not be processed. Check the file and try again."
    )
    return f"{filename}: {message}" if filename else message


def _unique_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate repeated evidence by source section and quote for display."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in evidence:
        key = (str(item.get("source_section", "")), str(item.get("quote", "")))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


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


def _cap_notice(result: dict[str, Any], *, recruiter: bool = False) -> str:
    """Return accurate wording for a binding or non-binding triggered cap."""
    raw_score = result["raw_score"]
    cap_value = result["cap_value"]
    if raw_score <= cap_value:
        return (
            f"Cap triggered but not binding (raw score {raw_score:.1f} is already below "
            f"{cap_value:.1f})."
        )
    if recruiter:
        return f"Cap applied at {cap_value:.1f}/100; raw score was {raw_score:.1f}/100."
    return (
        f"Score capped at {cap_value:.1f}/100 because mandatory requirements were unmet. "
        f"Raw score: {raw_score:.1f}/100."
    )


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
        cap_notice = _cap_notice(result)
        (st.warning if raw_score > result["cap_value"] else st.info)(cap_notice)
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
    evidence = _unique_evidence(result.get("evidence", []))
    if evidence:
        for item in evidence:
            st.markdown(
                f"> “{item['quote']}”  \n"
                f"`{item['source_section']}` — {item['supports_requirement']}"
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


def _show_recruiter_result(payload: dict[str, Any]) -> None:
    """Render the anonymous Recruiter ranking and non-fatal file errors."""
    st.warning(payload["human_decision_notice"])
    ranked = payload.get("ranked_candidates", [])
    st.subheader("Ranking")
    if ranked:
        st.dataframe(
            [
                {
                    "identifier": candidate["candidate_id"],
                    "final_score": candidate["match_result"]["overall_score"],
                    "raw_score": candidate["match_result"]["raw_score"],
                    "cap_applied": candidate["match_result"]["cap_applied"],
                    "confidence": candidate["match_result"]["confidence_level"],
                    "items_redacted": candidate["anonymization_report"]["redaction_count"],
                }
                for candidate in ranked
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No resume could be ranked.")

    errors = payload.get("errors", [])
    if errors:
        st.subheader("Files not ranked")
        for error in errors:
            st.error(_readable_error(error, filename=error.get("filename")))

    for candidate in ranked:
        result = candidate["match_result"]
        with st.expander(candidate["candidate_id"]):
            first, second, third = st.columns(3)
            first.metric("Final score", f"{result['overall_score']:.1f}/100")
            second.metric("Raw score", f"{result['raw_score']:.1f}/100")
            third.metric("Confidence", result["confidence_level"])
            if result["cap_applied"]:
                cap_notice = _cap_notice(result, recruiter=True)
                (st.warning if result["raw_score"] > result["cap_value"] else st.info)(cap_notice)
            for warning in result.get("warnings", []):
                st.info(warning)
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
            _show_requirements("Met requirements", result.get("met_requirements", []))
            _show_requirements("Unmet requirements", result.get("unmet_requirements", []))
            st.subheader("Justification")
            st.write(result["explanation"])
            st.subheader("Evidence quotes")
            evidence = _unique_evidence(result.get("evidence", []))
            if evidence:
                for item in evidence:
                    st.markdown(
                        f"> “{item['quote']}”  \n"
                        f"`{item['source_section']}` — {item['supports_requirement']}"
                    )
            else:
                st.caption("No verified evidence quotes were returned.")
            st.caption(f"{candidate['anonymization_report']['redaction_count']} items redacted.")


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
            body = response.json()
            st.error(f"Candidate analysis failed: {_readable_error(body.get('detail', body))}")
            return
        _show_result(response.json())


def _recruiter_tab() -> None:
    """Render the Recruiter-mode batch ranking form."""
    st.header("Recruiter mode")
    st.warning(HUMAN_DECISION_NOTICE)
    st.write("Upload one job posting and multiple synthetic or local resumes.")
    job_text = st.text_area("Paste job posting", height=220, key="recruiter_job_text")
    job_file = st.file_uploader(
        "Or upload a job posting",
        type=["pdf", "docx", "txt"],
        key="recruiter_job",
    )
    resumes = st.file_uploader(
        "Resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="recruiter_resumes",
    )
    output_language = st.selectbox(
        "Ranking language",
        options=["auto", "es", "en"],
        format_func=lambda value: {"auto": "Auto", "es": "Español", "en": "English"}[value],
        key="recruiter_language",
    )

    if job_text.strip() and job_file is not None:
        st.warning("Provide pasted job text or a job file, not both.")
    if st.button("Rank candidates", type="primary"):
        if not resumes:
            st.error("Upload at least one resume.")
            return
        if not job_text.strip() and job_file is None:
            st.error("Paste a job posting or upload one.")
            return
        if job_text.strip() and job_file is not None:
            return

        files: list[tuple[str, tuple[str, bytes, str]]] = [
            (
                "resumes",
                (resume.name, resume.getvalue(), resume.type or "application/octet-stream"),
            )
            for resume in resumes
        ]
        data = {"output_language": output_language}
        if job_file is not None:
            files.append(
                (
                    "job_file",
                    (
                        job_file.name,
                        job_file.getvalue(),
                        job_file.type or "application/octet-stream",
                    ),
                )
            )
        else:
            data["job_text"] = job_text

        try:
            response = httpx.post(
                f"{API_BASE_URL.rstrip('/')}/recruiter/rank",
                files=files,
                data=data,
                timeout=180.0,
            )
        except httpx.HTTPError as exc:
            st.error(f"API unavailable: {exc}")
            return
        if response.is_error:
            body = response.json()
            if body.get("errors"):
                st.warning(body.get("human_decision_notice", HUMAN_DECISION_NOTICE))
                st.subheader("Files not ranked")
                for error in body["errors"]:
                    st.error(
                        _readable_error(
                            error,
                            filename=error.get("filename"),
                            job=error.get("filename") == getattr(job_file, "name", None),
                        )
                    )
            else:
                st.error(f"Recruiter ranking failed: {_readable_error(body.get('detail', body))}")
            return
        _show_recruiter_result(response.json())


def main() -> None:
    """Run the two-tab CVMatch UI."""
    st.set_page_config(page_title="CVMatch", page_icon="📄", layout="wide")
    st.title("CVMatch")
    st.caption("Responsible, explainable resume-to-job matching")
    candidate_tab, recruiter_tab = st.tabs(["Candidate", "Recruiter"])
    with candidate_tab:
        _candidate_tab()
    with recruiter_tab:
        _recruiter_tab()


if __name__ == "__main__":
    main()
