"""Embedding client abstraction, deterministic mock, and lazy SentenceTransformers client."""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any

from cvmatch.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9\+#]+", re.IGNORECASE)

# Minimal cross-lingual canonicalizer for deterministic mock embeddings (ES <-> EN).
_MOCK_CONCEPT_ALIASES: dict[str, str] = {
    "desarrollador": "developer",
    "desarrolladora": "developer",
    "ingeniero": "engineer",
    "ingeniera": "engineer",
    "experiencia": "experience",
    "datos": "data",
    "analitica": "analytics",
    "analítica": "analytics",
    "pruebas": "testing",
    "contenedores": "docker",
    "relacionales": "relational",
    "bases": "databases",
    "espanol": "spanish",
    "español": "spanish",
    "ingles": "english",
    "inglés": "english",
    "remoto": "remote",
    "hibrido": "hybrid",
    "híbrido": "hybrid",
    "apis": "api",
    "microservicios": "microservices",
    "backend": "backend",
    "fullstack": "fullstack",
    "postgres": "postgresql",
    "js": "javascript",
    "ts": "typescript",
}


class EmbeddingError(Exception):
    """Raised when embedding generation or configuration fails."""


class EmbeddingClient(ABC):
    """Provider-agnostic interface for text embedding generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return identifier of the active embedding provider."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of texts into dense float vectors."""


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


class MockEmbeddingClient(EmbeddingClient):
    """Deterministic offline hashing embedder for tests and zero-download development."""

    def __init__(self, *, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "mock"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode texts deterministically using normalized bilingual tokens and bigrams."""
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimensions
            tokens = [
                _MOCK_CONCEPT_ALIASES.get(tok.lower(), tok.lower())
                for tok in _TOKEN_RE.findall(text)
            ]
            features = list(tokens)
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

            for feat in features:
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self._dimensions
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vec[idx] += sign

            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class SentenceTransformersEmbeddingClient(EmbeddingClient):
    """Multilingual embedding client backed by sentence-transformers (loaded lazily)."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self._model_name = model_name
        self._model: Any = None

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "sentence-transformers"

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode texts using the lazily loaded SentenceTransformer model."""
        if not texts:
            return []
        model = self._get_model()
        encoded = model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in encoded]


def create_embedding_client(settings: Settings | None = None) -> EmbeddingClient:
    """Instantiate the configured EmbeddingClient implementation."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "mock":
        return MockEmbeddingClient()
    if cfg.embedding_provider == "sentence-transformers":
        return SentenceTransformersEmbeddingClient(model_name=cfg.embedding_model)
    raise EmbeddingError(f"Unsupported embedding provider: {cfg.embedding_provider}")
