# CVMatch

CVMatch is an explainable, responsibility-first resume-to-job matching application with two modes built on a shared core:

- **Candidate Mode:** Analyzes 1 resume against 1 job posting to provide a match breakdown, missing requirements, keywords, and tailoring advice.
- **Recruiter Mode:** Anonymizes resumes before scoring and produces an explained, evidence-backed candidate ranking as human decision support.

> **Status:** Phase 1 foundation complete. See [docs/PLAN.md](docs/PLAN.md) for the living architecture and phase roadmap.

## Quick Verification (Local)

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy src
pytest -q
```
