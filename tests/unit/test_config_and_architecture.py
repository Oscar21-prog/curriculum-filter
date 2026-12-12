"""Tests for configuration constants and core/adapter architectural boundaries."""

import ast
from pathlib import Path

from cvmatch.config import (
    CATEGORY_WEIGHTS,
    DEFAULT_MUST_HAVE_SCORE_CAP,
    HUMAN_DECISION_NOTICE,
    Settings,
)


def test_default_settings_and_constants() -> None:
    """Verify safe defaults and immutable scoring constants."""
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "mock"
    assert settings.embedding_provider == "mock"
    assert settings.must_have_score_cap == DEFAULT_MUST_HAVE_SCORE_CAP == 60.0
    assert abs(sum(CATEGORY_WEIGHTS.values()) - 100.0) < 1e-6
    assert (
        HUMAN_DECISION_NOTICE == "This tool supports the decision but does not replace it. "
        "The final decision must be made by a person."
    )


def test_core_does_not_import_fastapi_or_streamlit() -> None:
    """Enforce architecture rule: src/cvmatch/core must not import FastAPI or Streamlit."""
    core_dir = Path(__file__).resolve().parents[2] / "src" / "cvmatch" / "core"
    forbidden = {"fastapi", "streamlit"}

    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden, f"{py_file} imports {top_pkg}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden, f"{py_file} imports {top_pkg}"
