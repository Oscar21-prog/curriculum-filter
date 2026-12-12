"""Shared type aliases for core domain models."""

from typing import Literal

OutputLanguage = Literal["auto", "es", "en"]
ResolvedLanguage = Literal["es", "en"]
DetectedLanguage = Literal["es", "en", "unknown"]
