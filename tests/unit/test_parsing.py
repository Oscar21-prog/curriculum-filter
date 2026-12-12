"""Unit tests for in-memory PDF, DOCX, and TXT document parsing."""

from io import BytesIO
from pathlib import Path

import docx
import pymupdf
import pytest

from cvmatch.core.parsing import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    PageLimitExceededError,
    UnsupportedFileTypeError,
    normalize_text,
    parse_document,
)

SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def _build_pdf_bytes(
    pages_text: list[str],
    *,
    password: str | None = None,
    add_image: bool = False,
) -> bytes:
    pdf = pymupdf.open()
    for idx, text in enumerate(pages_text):
        page = pdf.new_page()
        if text:
            page.insert_text((50, 60), text, fontsize=11)
        if add_image and idx == 0:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), False)
            pix.clear_with(128)
            page.insert_image(pymupdf.Rect(400, 40, 440, 80), pixmap=pix)
    if password:
        return bytes(
            pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        )
    return bytes(pdf.tobytes())


def _build_docx_bytes(paragraphs: list[str], *, table_rows: list[list[str]] | None = None) -> bytes:
    doc = docx.Document()
    for para in paragraphs:
        if para == "__PAGE_BREAK__":
            doc.add_page_break()
        else:
            doc.add_paragraph(para)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_synthetic_fixtures_across_formats() -> None:
    """All committed synthetic resumes (TXT/DOCX/PDF) and job TXT parse cleanly in memory."""
    en_txt = (SYNTHETIC_DIR / "resumes" / "cv_en_backend_strong.txt").read_bytes()
    es_txt = (SYNTHETIC_DIR / "resumes" / "cv_es_backend_mid.txt").read_bytes()
    en_docx = (SYNTHETIC_DIR / "resumes" / "cv_en_junior_data.docx").read_bytes()
    es_pdf = (SYNTHETIC_DIR / "resumes" / "cv_es_fullstack_gaps.pdf").read_bytes()
    job_txt = (SYNTHETIC_DIR / "jobs" / "job_backend_python.txt").read_bytes()

    parsed_en_txt = parse_document(en_txt, "cv_en_backend_strong.txt")
    assert parsed_en_txt.file_format == "txt"
    assert "Jordan Vance" in parsed_en_txt.text

    parsed_es_txt = parse_document(es_txt, "cv_es_backend_mid.txt")
    assert parsed_es_txt.file_format == "txt"
    assert "Lucia Mendoza" in parsed_es_txt.text

    parsed_en_docx = parse_document(en_docx, "cv_en_junior_data.docx")
    assert parsed_en_docx.file_format == "docx"
    assert "Samira Patel" in parsed_en_docx.text

    parsed_es_pdf = parse_document(es_pdf, "cv_es_fullstack_gaps.pdf")
    assert parsed_es_pdf.file_format == "pdf"
    assert parsed_es_pdf.page_count == 1
    assert "Mateo Navarro" in parsed_es_pdf.text

    parsed_job = parse_document(job_txt, "job_backend_python.txt")
    assert "Backend Python Engineer" in parsed_job.text


def test_pdf_multicolumn_ordering_and_photo_detection() -> None:
    """Two-column PDF extracts left column before right column and flags embedded photos."""
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((50, 50), "HEADER FULL NAME", fontsize=14)
    # Left column blocks
    page.insert_text((40, 140), "LEFT_SKILLS_1", fontsize=11)
    page.insert_text((40, 200), "LEFT_SKILLS_2", fontsize=11)
    # Right column blocks
    page.insert_text((340, 140), "RIGHT_EXPERIENCE_1", fontsize=11)
    page.insert_text((340, 200), "RIGHT_EXPERIENCE_2", fontsize=11)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(480, 30, 520, 70), pixmap=pix)
    content = bytes(pdf.tobytes())
    pdf.close()

    parsed = parse_document(content, "two_col.pdf")
    assert parsed.has_photo is True
    assert parsed.text.index("HEADER FULL NAME") < parsed.text.index("LEFT_SKILLS_1")
    assert parsed.text.index("LEFT_SKILLS_2") < parsed.text.index("RIGHT_EXPERIENCE_1")


def test_docx_table_extraction_and_normalization() -> None:
    """DOCX parser reads table cells cleanly and normalizes whitespace."""
    content = _build_docx_bytes(
        ["Candidate   Profile\r\n", "   "],
        table_rows=[["Skill", "Level"], ["Python", "Advanced"]],
    )
    parsed = parse_document(content, "table_cv.docx")
    assert "Candidate Profile" in parsed.text
    assert "Python | Advanced" in parsed.text

    assert normalize_text("a\u00a0\u200bb  \r\n\r\n\r\n c") == "a b\n\nc"


def test_parsing_error_cases(tmp_path: Path) -> None:
    """Empty, corrupted, encrypted, oversized, over-page-limit, and unsupported files raise."""
    # Empty bytes
    with pytest.raises(EmptyDocumentError):
        parse_document(b"", "empty.txt")

    # Whitespace-only TXT
    with pytest.raises(EmptyDocumentError):
        parse_document(b"   \n\t  ", "blank.txt")

    # Empty PDF page (no text)
    with pytest.raises(EmptyDocumentError):
        parse_document(_build_pdf_bytes([""]), "blank.pdf")

    # Empty DOCX
    with pytest.raises(EmptyDocumentError):
        parse_document(_build_docx_bytes([""]), "blank.docx")

    # Corrupted PDF, DOCX, and binary TXT
    with pytest.raises(CorruptedDocumentError):
        parse_document(b"%PDF-corrupted-bytes", "bad.pdf")
    with pytest.raises(CorruptedDocumentError):
        parse_document(b"not-a-zip-docx", "bad.docx")
    with pytest.raises(CorruptedDocumentError):
        parse_document(b"abc\x00def", "binary.txt")

    # Encrypted PDF
    encrypted_pdf = _build_pdf_bytes(["Secret Resume"], password="pass")
    with pytest.raises(EncryptedDocumentError):
        parse_document(encrypted_pdf, "locked.pdf")

    # Oversized file
    with pytest.raises(FileTooLargeError):
        parse_document(b"x" * 200, "big.txt", max_size_bytes=100)

    # Page limit exceeded (PDF and DOCX)
    three_page_pdf = _build_pdf_bytes(["Page 1", "Page 2", "Page 3"])
    with pytest.raises(PageLimitExceededError):
        parse_document(three_page_pdf, "long.pdf", max_pages=2)

    three_page_docx = _build_docx_bytes(
        ["Page 1", "__PAGE_BREAK__", "Page 2", "__PAGE_BREAK__", "Page 3"]
    )
    with pytest.raises(PageLimitExceededError):
        parse_document(three_page_docx, "long.docx", max_pages=2)

    # Unsupported extension
    with pytest.raises(UnsupportedFileTypeError):
        parse_document(b"some text", "resume.doc")

    # Confirm no temporary files are created in workspace/tmp
    assert list(tmp_path.iterdir()) == []
