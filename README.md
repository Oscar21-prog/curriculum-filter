# CVMatch

CVMatch is an explainable, responsibility-first resume-to-job matching application with two modes built on a shared core:

- **Candidate Mode:** Analyzes 1 resume against 1 job posting to provide a match breakdown, missing requirements, keywords, and tailoring advice.
- **Recruiter Mode:** Anonymizes resumes before scoring and produces an explained, evidence-backed candidate ranking as human decision support.

> **Status:** Phase 3 matching and evidence-backed explanation engine complete. See [docs/PLAN.md](docs/PLAN.md) for the living architecture and phase roadmap.

## Scoring Formula & Explainability

`score_match()` strictly accepts `AnonymizedCVData` (never raw `CVData` with contact or protected attributes) and computes a transparent weighted score from 0 to 100:

$$\text{raw\_score} = \sum_{c} \frac{w_c}{100} \cdot s_c$$

| Category | Weight ($w_c$) | What It Evaluates |
|---|---:|---|
| `mandatory_rules` | 25% | `must_have_requirements` + mandatory languages (years, degree, skills, rules) |
| `technical_skills` | 25% | Normalized & synonym-mapped coverage of `tech_stack` (e.g. `JS` = `JavaScript`, `Postgres` = `PostgreSQL`) |
| `semantic_relevance` | 25% | Cosine similarity via `EmbeddingClient` (`mock` for CI/dev, lazy `sentence-transformers` multilingual model for runtime) |
| `experience_alignment` | 10% | Estimated years of experience vs `min_years_experience` |
| `languages_location_mode` | 10% | Required/preferred languages (CEFR-aware) and `work_mode` (unspecified constraints add no penalty) |
| `nice_to_have` | 5% | Preferred qualifications without outweighing mandatory gaps |

- **Mandatory Requirement Cap (`MUST_HAVE_SCORE_CAP = 60.0`):** If any mandatory requirement is unmet, `overall_score = min(raw_score, MUST_HAVE_SCORE_CAP)`. `MatchResult` always returns both `raw_score` and `overall_score`, `cap_applied`, `cap_value`, `capped_by_requirements`, and an explicit warning.
- **Substring-Verified Evidence:** `explain_match()` verifies every quoted snippet against the original resume text and drops any quote that is not a verifiable substring, while respecting `output_language` (`auto | es | en`).
- **Known Matching Limitations (v1):** Category weights (`25/25/25/10/10/5`) are a fixed v1 baseline pending Phase 6 synthetic benchmark evaluation, and `SKILL_SYNONYMS` is a static curated map that does not automatically cover emerging or niche tool aliases.

## Privacy Note (In-Memory Parsing)

Uploaded resumes and job postings (`.pdf`, `.docx`, `.txt`) are parsed strictly in memory (`bytes` / `BytesIO` / `pymupdf` memory streams) with configurable file-size (`MAX_UPLOAD_SIZE_MB=5`) and page-count (`MAX_RESUME_PAGES=15`) limits. Documents are never persisted to disk or a database.

## Quick Verification (Local)

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy src
pytest -q
```
