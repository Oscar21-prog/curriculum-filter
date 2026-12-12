"""Resume-to-job matching engine, embeddings, skill normalization, and hard rules."""

from cvmatch.core.matching.embeddings import (
    EmbeddingClient,
    EmbeddingError,
    MockEmbeddingClient,
    SentenceTransformersEmbeddingClient,
    cosine_similarity,
    create_embedding_client,
)
from cvmatch.core.matching.rules import estimate_experience_years
from cvmatch.core.matching.scorer import cv_to_stripped_view, resolve_output_language, score_match
from cvmatch.core.matching.skills import (
    SKILL_SYNONYMS,
    extract_canonical_skills_from_text,
    normalize_skill_name,
)

__all__ = [
    "EmbeddingClient",
    "EmbeddingError",
    "MockEmbeddingClient",
    "SKILL_SYNONYMS",
    "SentenceTransformersEmbeddingClient",
    "cosine_similarity",
    "create_embedding_client",
    "cv_to_stripped_view",
    "estimate_experience_years",
    "extract_canonical_skills_from_text",
    "normalize_skill_name",
    "resolve_output_language",
    "score_match",
]
