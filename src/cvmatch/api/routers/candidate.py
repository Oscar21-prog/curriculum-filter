"""Candidate-mode API adapter for in-memory resume analysis."""

from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from cvmatch.config import Settings
from cvmatch.core.advice import generate_candidate_advice
from cvmatch.core.explain import explain_match
from cvmatch.core.extraction import parse_cv, parse_job
from cvmatch.core.llm import create_llm_client
from cvmatch.core.matching import create_embedding_client, cv_to_stripped_view, score_match
from cvmatch.core.models import CandidateAdvice, MatchResult, OutputLanguage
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

router = APIRouter(prefix="/candidate", tags=["candidate"])


class CandidateAnalysisResponse(BaseModel):
    """Typed response returned by Candidate mode."""

    model_config = ConfigDict(extra="forbid")

    resume_filename: str = Field(description="Original resume filename; content is not persisted.")
    job_filename: str | None = Field(
        default=None,
        description="Job filename when the posting was uploaded as a file.",
    )
    job_input: Literal["text", "file"]
    match_result: MatchResult
    advice: CandidateAdvice


class ErrorResponse(BaseModel):
    """Consistent error shape documented by the endpoint."""

    detail: dict[str, str]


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
    """Read one upload in memory and reject it once the configured byte limit is exceeded."""
    filename = upload.filename or ""
    if not filename.strip():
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


def _parsing_http_error(exc: ParsingError) -> HTTPException:
    """Map parser failures to clear, stable HTTP error codes."""
    if isinstance(exc, EmptyDocumentError):
        status_code, code = 400, "empty_document"
    elif isinstance(exc, UnsupportedFileTypeError):
        status_code, code = 415, "unsupported_file_type"
    elif isinstance(exc, FileTooLargeError):
        status_code, code = 413, "file_too_large"
    elif isinstance(exc, PageLimitExceededError):
        status_code, code = 413, "page_limit_exceeded"
    elif isinstance(exc, EncryptedDocumentError):
        status_code, code = 422, "encrypted_document"
    elif isinstance(exc, CorruptedDocumentError):
        status_code, code = 422, "corrupted_document"
    else:
        status_code, code = 422, "document_parsing_error"
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": str(exc)},
    )


@router.post(
    "/analyze",
    response_model=CandidateAnalysisResponse,
    response_model_exclude_none=False,
    summary="Analyze one resume against one job posting",
    response_description="Explainable match score and grounded candidate advice.",
    description=(
        "Accepts one PDF, DOCX, or TXT resume and either pasted job text or a job file. "
        "All content is parsed and discarded in memory; no upload is persisted. "
        "Use output_language=auto to follow the resume language."
    ),
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Missing, empty, or conflicting job input.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {"code": "empty_document", "message": "Resume file is empty."}
                    }
                }
            },
        },
        413: {
            "model": ErrorResponse,
            "description": "Upload or page limit exceeded.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "code": "file_too_large",
                            "message": "resume exceeds the configured limit.",
                        }
                    }
                }
            },
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported resume or job file type.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "code": "unsupported_file_type",
                            "message": "Supported formats: .pdf, .docx, .txt.",
                        }
                    }
                }
            },
        },
        422: {
            "model": ErrorResponse,
            "description": "Corrupted or encrypted document.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "code": "corrupted_document",
                            "message": "Unable to open document.",
                        }
                    }
                }
            },
        },
    },
)
async def analyze_candidate(
    request: Request,
    resume: Annotated[
        UploadFile,
        File(description="Resume file in PDF, DOCX, or TXT format; processed in memory."),
    ],
    job_text: Annotated[
        str | None,
        Form(description="Pasted job posting text; provide this or job_file, not both."),
    ] = None,
    job_file: Annotated[
        UploadFile | None,
        File(description="Optional job posting file in PDF, DOCX, or TXT format."),
    ] = None,
    output_language: Annotated[
        OutputLanguage,
        Form(description="Advice language: auto, es, or en."),
    ] = "auto",
) -> CandidateAnalysisResponse:
    """Run parse, score, explain, and advice for a single candidate request."""
    settings = _settings_from_request(request)
    has_job_text = job_text is not None and bool(job_text.strip())
    if has_job_text and job_file is not None:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "conflicting_job_inputs",
                "message": "Provide either job_text or job_file, not both.",
            },
        )
    if not has_job_text and job_file is None:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "missing_job_input",
                "message": "Provide non-empty job_text or a job_file.",
            },
        )

    try:
        resume_content = await _read_upload(resume, settings, "Resume")
        resume_filename = resume.filename or "resume"
        resume_document = parse_document(
            resume_content,
            resume_filename,
            max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
            max_pages=settings.max_resume_pages,
        )

        if has_job_text:
            assert job_text is not None
            job_content = job_text.encode("utf-8")
            job_filename = None
            job_document = parse_document(
                job_content,
                "job.txt",
                max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
                max_pages=settings.max_resume_pages,
            )
            job_input: Literal["text", "file"] = "text"
        else:
            assert job_file is not None
            job_content = await _read_upload(job_file, settings, "Job posting")
            job_filename = job_file.filename
            job_document = parse_document(
                job_content,
                job_filename or "job.txt",
                max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
                max_pages=settings.max_resume_pages,
            )
            job_input = "file"

        llm_client = create_llm_client(settings)
        embedding_client = create_embedding_client(settings)
        cv = parse_cv(resume_document, llm_client=llm_client)
        job = parse_job(job_document, llm_client=llm_client)
        anonymized_view = cv_to_stripped_view(cv)
        scored = score_match(
            anonymized_view,
            job,
            embedding_client=embedding_client,
            must_have_score_cap=settings.must_have_score_cap,
            output_language=output_language,
            prefer_cv_language=True,
            evaluate_location=False,
        )
        explained = explain_match(
            anonymized_view,
            job,
            scored,
            source_text=resume_document.text,
            output_language=output_language,
            prefer_cv_language=True,
            llm_client=llm_client,
        )
        advice = generate_candidate_advice(
            cv,
            job,
            explained,
            source_text=resume_document.text,
            output_language=output_language,
            location_evaluated=False,
        )
    except ParsingError as exc:
        raise _parsing_http_error(exc) from exc

    return CandidateAnalysisResponse(
        resume_filename=resume_filename,
        job_filename=job_filename,
        job_input=job_input,
        match_result=explained,
        advice=advice,
    )
