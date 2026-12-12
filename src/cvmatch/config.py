"""Application configuration and immutable scoring/policy constants."""

from functools import lru_cache
from types import MappingProxyType
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Configurable default score cap applied when any mandatory requirement is unmet.
DEFAULT_MUST_HAVE_SCORE_CAP: float = 60.0

# Fixed v1 category weights (sum = 100) for consistent fairness testing.
CATEGORY_WEIGHTS: MappingProxyType[str, float] = MappingProxyType(
    {
        "mandatory_rules": 25.0,
        "technical_skills": 25.0,
        "semantic_relevance": 25.0,
        "experience_alignment": 10.0,
        "languages_location_mode": 10.0,
        "nice_to_have": 5.0,
    }
)

# Mandatory notice displayed in Recruiter mode.
HUMAN_DECISION_NOTICE: str = (
    "This tool supports the decision but does not replace it. "
    "The final decision must be made by a person."
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CVMatch"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"

    llm_provider: Literal["mock", "gemini"] = "mock"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)

    embedding_provider: Literal["mock", "sentence-transformers"] = "mock"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    must_have_score_cap: float = Field(default=DEFAULT_MUST_HAVE_SCORE_CAP, ge=0.0, le=100.0)
    max_upload_size_mb: int = Field(default=5, ge=1, le=50)
    max_resume_pages: int = Field(default=15, ge=1, le=100)
    max_recruiter_resumes: int = Field(default=10, ge=1, le=100)
    max_recruiter_total_size_mb: int = Field(default=25, ge=1, le=250)
    api_base_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
