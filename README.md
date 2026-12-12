# CVMatch

CVMatch is an explainable, responsibility-first resume-to-job matching application with two modes built on a shared core:

- **Candidate Mode:** Analyzes 1 resume against 1 job posting to provide a match breakdown, missing requirements, keywords, and tailoring advice.
- **Recruiter Mode:** Anonymizes resumes before scoring and produces an explained, evidence-backed candidate ranking as human decision support.

> **Status:** Phase 2 parsing and structured extraction complete. See [docs/PLAN.md](docs/PLAN.md) for the living architecture and phase roadmap.

## Privacy Note (In-Memory Parsing)

Uploaded resumes and job postings (`.pdf`, `.docx`, `.txt`) are parsed strictly in memory (`bytes` / `BytesIO` / `pymupdf` memory streams) with configurable file-size (`MAX_UPLOAD_SIZE_MB=5`) and page-count (`MAX_RESUME_PAGES=15`) limits. Documents are never persisted to disk or a database.

## Quick Verification (Local)

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy src
pytest -q
```
