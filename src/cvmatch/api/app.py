"""FastAPI application factory and health endpoint."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from cvmatch.api.routers.candidate import router as candidate_router
from cvmatch.api.routers.recruiter import router as recruiter_router
from cvmatch.config import Settings, get_settings
from cvmatch.core.llm import (
    LLMConfigurationError,
    LLMProviderError,
    LLMValidationError,
)


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    app: str
    version: str
    llm_provider: str
    embedding_provider: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Explainable resume-to-job matching API with Candidate advice "
            "and anonymized Recruiter decision support."
        ),
    )
    application.state.settings = cfg
    application.include_router(candidate_router)
    application.include_router(recruiter_router)

    @application.exception_handler(LLMConfigurationError)
    async def handle_llm_config_error(
        _request: Request, exc: LLMConfigurationError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(LLMValidationError)
    async def handle_llm_validation_error(
        _request: Request, exc: LLMValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @application.exception_handler(LLMProviderError)
    async def handle_llm_provider_error(_request: Request, exc: LLMProviderError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Return service status and active provider names without exposing secrets."""
        return HealthResponse(
            status="ok",
            app=cfg.app_name,
            version=cfg.app_version,
            llm_provider=cfg.llm_provider,
            embedding_provider=cfg.embedding_provider,
        )

    return application


app = create_app()
