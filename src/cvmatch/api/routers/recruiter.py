"""Recruiter-mode API adapter for anonymized batch ranking."""

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from cvmatch.config import HUMAN_DECISION_NOTICE, Settings
from cvmatch.core.anonymization import (
    anonymize_cv,
    anonymized_cv_to_text,
    assign_stable_candidate_ids,
)
from cvmatch.core.explain import explain_match
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import create_llm_client
from cvmatch.core.matching import create_embedding_client, score_match
from cvmatch.core.matching.scorer import resolve_output_language
from cvmatch.core.models import (
    AnonymizedCVData,
    OutputLanguage,
    RankedCandidate,
    RecruiterError,
    RecruiterRanking,
)
from cvmatch.core.parsing import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    PageLimitExceededError,
    ParsingError,
    UnsupportedFileTypeError,
    parse_document,
)

router = APIRouter(prefix="/recruiter", tags=["recruiter"])


class RecruiterErrorResponse(BaseModel):
    """Consistent error shape for invalid batch-level requests."""

    model_config = ConfigDict(extra="forbid")

    detail: dict[str, str]
    human_decision_notice: str = HUMAN_DECISION_NOTICE


class RecruiterBatchErrorResponse(BaseModel):
    """Structured 422 response for invalid jobs or batches with no valid resumes."""

    model_config = ConfigDict(extra="forbid")

    errors: list[RecruiterError]
    human_decision_notice: str = HUMAN_DECISION_NOTICE


def _settings_from_request(request: Request) -> Settings:
    """Read settings attached by the application factory."""
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, Settings):
        raise HTTPException(
            status_code=500,
            detail={
                "code": "configuration_error",
                "message": "Application settings are unavailable.",
            },
        )
    return settings


async def _read_upload(upload: UploadFile, settings: Settings, label: str) -> bytes:
    """Read one upload in memory up to the configured per-file limit."""
    if not upload.filename or not upload.filename.strip():
        raise UnsupportedFileTypeError(f"{label} filename is required.")
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise FileTooLargeError(
            f"{label} exceeds the configured limit of {settings.max_upload_size_mb} MB."
        )
    if not content:
        raise EmptyDocumentError(f"{label} file is empty.")
    return content


def _parsing_code(exc: ParsingError) -> str:
    """Map parser exceptions to stable response codes."""
    if isinstance(exc, EmptyDocumentError):
        return "empty_document"
    if isinstance(exc, UnsupportedFileTypeError):
        return "unsupported_file_type"
    if isinstance(exc, FileTooLargeError):
        return "file_too_large"
    if isinstance(exc, PageLimitExceededError):
        return "page_limit_exceeded"
    if isinstance(exc, EncryptedDocumentError):
        return "encrypted_document"
    if isinstance(exc, CorruptedDocumentError):
        return "corrupted_document"
    return "document_parsing_error"


def _file_error(filename: str, exc: ParsingError) -> RecruiterError:
    """Build a safe per-file error without including document content."""
    return RecruiterError(filename=filename, code=_parsing_code(exc), message=str(exc))


def _analysis_error(filename: str) -> RecruiterError:
    """Build a generic safe error for extraction or matching failures."""
    return RecruiterError(
        filename=filename,
        code="analysis_error",
        message="The resume could not be extracted or analyzed and was not ranked.",
    )


def _rank_key(candidate: RankedCandidate) -> tuple[float, float, int, str]:
    """Return the documented deterministic ranking key."""
    met_must_have = sum(
        1
        for assessment in candidate.match_result.met_requirements
        if assessment.is_must_have and assessment.status in ("met", "partial")
    )
    return (
        -candidate.match_result.overall_score,
        -candidate.match_result.raw_score,
        -met_must_have,
        candidate.candidate_id,
    )


def _sort_candidates(candidates: list[RankedCandidate]) -> list[RankedCandidate]:
    """Sort and number candidates using only anonymized result fields."""
    sorted_candidates = sorted(candidates, key=_rank_key)
    return [
        candidate.model_copy(update={"rank": rank})
        for rank, candidate in enumerate(sorted_candidates, start=1)
    ]


def _batch_limit_error(filename: str) -> RecruiterError:
    """Report a resume skipped because the total batch limit was reached."""
    return RecruiterError(
        filename=filename,
        code="total_size_too_large",
        message="The resume was not read because the total batch size limit was reached.",
    )


def _batch_error_response(errors: list[RecruiterError]) -> JSONResponse:
    """Return a safe batch-level failure with the mandatory human notice."""
    payload = RecruiterBatchErrorResponse(errors=errors).model_dump(mode="json")
    return JSONResponse(status_code=422, content=payload)


def _request_error_response(status_code: int, code: str, message: str) -> JSONResponse:
    """Return validation errors with the same human-decision notice as ranked responses."""
    payload = RecruiterErrorResponse(detail={"code": code, "message": message}).model_dump(
        mode="json"
    )
    return JSONResponse(status_code=status_code, content=payload)


@router.post(
    "/rank",
    response_model=RecruiterRanking,
    response_model_exclude_none=False,
    summary="Rank multiple resumes against one job posting",
    response_description="Anonymized, explainable recruiter ranking with per-file errors.",
    description=(
        "Accepts one job posting and multiple PDF, DOCX, or TXT resumes. Extraction sees the "
        "raw resume only to create CVData; anonymization runs before scoring, embeddings, "
        "explanation, and any later LLM call. No upload is persisted."
    ),
    responses={
        400: {
            "model": RecruiterErrorResponse,
            "description": "Missing or conflicting job input, or no resumes.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "code": "missing_job_input",
                            "message": "Provide non-empty job_text or a job_file.",
                        }
                    }
                }
            },
        },
        413: {
            "model": RecruiterErrorResponse,
            "description": "The resume count or a batch size limit was exceeded.",
        },
        415: {
            "model": RecruiterErrorResponse,
            "description": "The job file type is unsupported.",
        },
        422: {
            "model": RecruiterBatchErrorResponse,
            "description": "The job file is invalid or no resume could be parsed.",
        },
    },
)
async def rank_recruiter(
    request: Request,
    resumes: Annotated[
        list[UploadFile],
        File(description="One or more resume files in PDF, DOCX, or TXT format."),
    ],
    job_text: Annotated[
        str | None,
        Form(description="Pasted job posting; provide this or job_file, not both."),
    ] = None,
    job_file: Annotated[
        UploadFile | None,
        File(description="Optional job posting file in PDF, DOCX, or TXT format."),
    ] = None,
    output_language: Annotated[
        OutputLanguage,
        Form(description="Ranking explanation language: auto, es, or en."),
    ] = "auto",
) -> RecruiterRanking | JSONResponse:
    """Extract, anonymize, score, explain, and rank a resume batch in memory."""
    settings = _settings_from_request(request)
    if not resumes:
        return _request_error_response(400, "missing_resumes", "Upload at least one resume.")
    if len(resumes) > settings.max_recruiter_resumes:
        return _request_error_response(
            413,
            "too_many_resumes",
            f"Upload at most {settings.max_recruiter_resumes} resumes per request.",
        )

    has_job_text = job_text is not None and bool(job_text.strip())
    if has_job_text and job_file is not None:
        return _request_error_response(
            400,
            "conflicting_job_inputs",
            "Provide either job_text or job_file, not both.",
        )
    if not has_job_text and job_file is None:
        return _request_error_response(
            400,
            "missing_job_input",
            "Provide non-empty job_text or a job_file.",
        )

    try:
        if has_job_text:
            assert job_text is not None
            job_content = job_text.encode("utf-8")
            job_filename = "job.txt"
        else:
            assert job_file is not None
            job_content = await _read_upload(job_file, settings, "Job posting")
            job_filename = job_file.filename or "job.txt"
        job_document = parse_document(
            job_content,
            job_filename,
            max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
            max_pages=settings.max_resume_pages,
        )
        llm_client = create_llm_client(settings)
        job = parse_job(job_document, llm_client=llm_client)
    except ParsingError as exc:
        return _batch_error_response([_file_error(job_filename, exc)])

    errors: list[RecruiterError] = []
    payloads: list[tuple[str, bytes]] = []
    total_bytes = 0
    max_total_bytes = settings.max_recruiter_total_size_mb * 1024 * 1024
    total_limit_reached = False
    for upload in resumes:
        filename = upload.filename or "(unnamed resume)"
        if total_limit_reached:
            errors.append(_batch_limit_error(filename))
            continue
        try:
            content = await _read_upload(upload, settings, "Resume")
        except ParsingError as exc:
            errors.append(_file_error(filename, exc))
            continue
        total_bytes += len(content)
        if total_bytes > max_total_bytes:
            errors.append(_batch_limit_error(filename))
            total_limit_reached = True
            continue
        payloads.append((filename, content))

    extracted: list[tuple[str, AnonymizedCVData]] = []
    embedding_client = create_embedding_client(settings)
    for filename, content in payloads:
        try:
            document = parse_document(
                content,
                filename,
                max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
                max_pages=settings.max_resume_pages,
            )
            cv = parse_cv(document, llm_client=llm_client)
            extracted.append((filename, anonymize_cv(cv)))
        except ParsingError as exc:
            errors.append(_file_error(filename, exc))
        except Exception:
            errors.append(_analysis_error(filename))

    anonymized_cvs = assign_stable_candidate_ids([cv for _filename, cv in extracted])
    records_by_id = {
        cv.candidate_id: (filename, cv)
        for (filename, _original_cv), cv in zip(extracted, anonymized_cvs, strict=True)
    }
    ranked: list[RankedCandidate] = []
    output_resolved = resolve_output_language(output_language, job=job)
    for candidate_id in sorted(records_by_id):
        filename, anonymized_cv = records_by_id[candidate_id]
        try:
            scored = score_match(
                anonymized_cv,
                job,
                embedding_client=embedding_client,
                must_have_score_cap=settings.must_have_score_cap,
                output_language=output_language,
            )
            explained = explain_match(
                anonymized_cv,
                job,
                scored,
                source_text=anonymized_cv_to_text(anonymized_cv),
                output_language=output_language,
                llm_client=llm_client,
            )
            ranked.append(
                RankedCandidate(
                    rank=1,
                    candidate_id=candidate_id,
                    match_result=explained,
                    anonymization_report=anonymized_cv.anonymization_report,
                )
            )
        except Exception:
            errors.append(_analysis_error(filename))

    if not ranked:
        if not errors:
            errors.append(
                RecruiterError(
                    filename="(resume batch)",
                    code="no_valid_resumes",
                    message="No resume could be parsed and analyzed.",
                )
            )
        return _batch_error_response(errors)

    return RecruiterRanking(
        job_title=job.title,
        ranked_candidates=_sort_candidates(ranked),
        errors=errors,
        output_language=output_resolved,
        limitations=[
            (
                "Indirect identifiers such as rare employers, universities, unusual projects, "
                "and date-role combinations can remain."
            ),
            "Regex-based scrubbing can miss unusual PII formats; human review is required.",
            (
                "Extraction is the only step that sees raw resume text and may call a real "
                "LLM provider."
            ),
        ],
    )
