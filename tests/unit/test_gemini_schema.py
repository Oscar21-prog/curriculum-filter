"""Offline tests for adapting Pydantic schemas to Gemini's schema dialect."""

import json
from collections.abc import Iterator
from typing import Any

import pytest

from cvmatch.core.llm.gemini import to_gemini_schema
from cvmatch.core.models import CVData, JobData


def _walk(value: Any) -> Iterator[Any]:
    """Yield every nested value in a JSON-compatible schema."""
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


@pytest.mark.parametrize("model", [CVData, JobData])
def test_gemini_schema_removes_unsupported_keywords_and_refs(model: type[Any]) -> None:
    """Real CVData and JobData schemas become Gemini-compatible JSON."""
    original = model.model_json_schema()
    transformed = to_gemini_schema(original)

    assert json.dumps(transformed)
    assert original != transformed
    assert all(
        not (
            isinstance(value, dict)
            and any(
                key in value
                for key in (
                    "additionalProperties",
                    "additional_properties",
                    "$ref",
                    "$defs",
                )
            )
        )
        for value in _walk(transformed)
    )


def test_gemini_schema_inlines_cv_refs_and_marks_optional_fields_nullable() -> None:
    """CVData refs are inlined and Pydantic optional fields use nullable."""
    schema = to_gemini_schema(CVData.model_json_schema())

    contact = schema["properties"]["contact"]
    experience = schema["properties"]["experience"]["items"]
    assert contact["properties"]["full_name"] == {"type": "string", "nullable": True}
    assert experience["properties"]["company"] == {"type": "string", "nullable": True}
    assert schema["properties"]["summary"] == {"type": "string", "nullable": True}


def test_gemini_schema_marks_job_optionals_nullable() -> None:
    """JobData optional scalar fields are converted without losing constraints."""
    schema = to_gemini_schema(JobData.model_json_schema())

    assert schema["properties"]["company"] == {"type": "string", "nullable": True}
    assert schema["properties"]["min_years_experience"] == {
        "minimum": 0.0,
        "type": "number",
        "nullable": True,
    }
    language = schema["properties"]["languages"]["items"]
    assert language["properties"]["level"] == {"type": "string", "nullable": True}
