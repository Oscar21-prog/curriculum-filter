"""Offline tests for the manual live extraction check helpers."""

import sys
from pathlib import Path

from cvmatch.core.models import CVData, EducationItem, ExperienceItem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.live_extraction_check import _contact_leaks  # noqa: E402


def test_contact_leaks_ignore_date_ranges_but_detect_real_phone_numbers() -> None:
    """Year ranges are ignored while a nine-digit phone candidate is reported."""
    dated_cv = CVData(
        experience=[
            ExperienceItem(
                role="Backend Engineer",
                start_date="2016",
                end_date="2020",
            )
        ],
        education=[EducationItem(degree="BSc Computer Engineering", dates="2016 - 2020")],
    )
    assert _contact_leaks(dated_cv, secret=None) == []

    phone_cv = CVData(summary="Phone: 123-456-7890")
    assert any("123-456-7890" in leak for leak in _contact_leaks(phone_cv, secret=None))

    short_number_cv = CVData(summary="Internal code: 1234-5678")
    assert _contact_leaks(short_number_cv, secret=None) == []
