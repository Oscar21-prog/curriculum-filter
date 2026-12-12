# CVMatch

CVMatch is an explainable, responsibility-first resume-to-job matching application with two modes built on a shared core:

- **Candidate Mode:** Analyzes 1 resume against 1 job posting to provide a match breakdown, missing requirements, keywords, and tailoring advice.
- **Recruiter Mode:** Anonymizes resumes before scoring and produces an explained, evidence-backed candidate ranking as human decision support.

> **Status:** Phase 5 anonymization and Recruiter mode are complete. Phase 6 evaluation remains. See [docs/PLAN.md](docs/PLAN.md) for the living architecture and phase roadmap.

## Architecture

```mermaid
flowchart LR
    User[Candidate] --> UI[Streamlit Candidate tab]
    UI -->|multipart request| API[FastAPI /candidate/analyze]
    API --> Parse[In-memory PDF/DOCX/TXT parsing]
    Parse --> Extract[LLMClient extraction]
    Extract --> Score[Core scoring + mock embeddings]
    Score --> Explain[Verified evidence explanation]
    Explain --> Advice[Grounded CandidateAdvice]
    Advice --> API
    API --> UI
    API -.-> Store[(No persistence)]
    Recruiter[Recruiter tab] -->|multipart batch| API2[FastAPI /recruiter/rank]
    API2 --> Parse2[In-memory extraction]
    Parse2 --> Anon[Deterministic anonymization]
    Anon --> Rank[Score + explain + rank]
    Rank --> API2
    API2 --> UI
```

The API adapter orchestrates the flow, while parsing, extraction, scoring, explanation, and advice remain in `cvmatch.core`. Candidate requests are processed in memory and discarded after the response. The default LLM and embedding providers are deterministic mocks.

## Candidate mode usage

### Local API and UI

```bash
copy .env.example .env
\.venv\Scripts\activate
pip install -e ".[dev]"
uvicorn cvmatch.api.app:app --reload
streamlit run src/cvmatch/ui/streamlit_app.py
```

Open the Streamlit URL, upload a synthetic or local resume, then paste or upload one job posting. The result shows the raw weighted score, final score after any mandatory cap, category rationales, met/unmet requirements, verified evidence quotes, missing keywords, and section-specific advice.

The API endpoint is `POST /candidate/analyze`. It accepts a `resume` upload and exactly one of `job_text` or `job_file`, plus `output_language=auto|es|en`. OpenAPI documentation is available at `/docs`.

### Recruiter mode

The endpoint `POST /recruiter/rank` accepts one job posting and repeated `resumes` uploads, plus `output_language=auto|es|en`. It returns anonymous identifiers, final/raw scores, cap status, confidence, verified evidence, anonymization counts, and non-fatal per-file errors. Valid candidates are sorted by final score, raw score, met must-have count, and then anonymous identifier.

The Recruiter tab always displays: “This tool supports the decision but does not replace it. The final decision must be made by a person.” It shows the anonymous ranking, detailed evidence, redaction counts, and files that could not be ranked.

### Docker Compose

```bash
docker compose up --build
```

The `api` service is available at `http://localhost:8000` and the UI at `http://localhost:8501`. Compose defaults to mock providers, reads optional values from `.env`, and exposes health checks for both services.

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

Recruiter mode additionally enforces `MAX_RECRUITER_RESUMES=10` and `MAX_RECRUITER_TOTAL_SIZE_MB=25`. Extraction is the only step that sees raw resume text, and it is the only step that may send resume text to a real LLM. With `LLM_PROVIDER=mock`, nothing leaves the machine; with a real provider, use only synthetic data. After extraction, contact/protected fields and known PII in free text are removed before matching, embeddings, explanation, or later LLM calls.

Candidate advice never turns a missing keyword into a claimed skill. It uses exact job terms and resume evidence, and phrases unsupported requirements as gaps to verify rather than achievements to invent. For onsite/hybrid jobs, geographic compatibility is explicitly reported as not evaluated when the candidate location is unavailable.

## Limitations

- The category weights are fixed in v1 (`25/25/25/10/10/5`) and still require the Phase 6 synthetic evaluation before any production interpretation.
- `SKILL_SYNONYMS` is a small, versioned static map. It does not automatically know emerging tools, niche aliases, or every multilingual spelling.
- DOCX page limits are approximate: the parser combines explicit page-break markers with an estimate of roughly 800 words per page. It is not a layout-faithful page counter.
- Embedding similarity is supportive evidence, not proof of a skill; deterministic rules and verified quotes remain visible.
- The score is decision support, not a hiring decision. Human review is required, especially for location, ambiguous requirements, fairness, privacy, GDPR, and EU AI Act obligations.

### Limits of anonymization

- Indirect identifiers such as rare employers, universities, unusual project names, and dates combined with roles can still identify a person.
- Regex-based scrubbing can miss unusual email, phone, URL, or natural-language PII formats.
- Deterministic redaction cannot decide whether an ambiguous phrase is identifying; it preserves known technology names to avoid damaging technical evidence.
- Recruitment screening is a high-risk use case under the EU AI Act and GDPR. This project has not been audited for legal compliance and requires human review.

Gemini model names expire and change over time. The current default is configured through `GEMINI_MODEL` (the `.env.example` value is only a starting point); update it without changing application code when the provider retires a model.

## Quick Verification (Local)

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy src
pytest -q
```
