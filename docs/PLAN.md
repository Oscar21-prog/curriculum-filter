# CVMatch — Project Plan (Living Document)

## Scope and phase gate

This document defines the architecture, domain models, agreed technical decisions, risks, and evaluation plan for CVMatch. It is maintained as a living document across phases.

Each phase must preserve the separation between reusable business logic in `src/cvmatch/core/` and its API/UI adapters (`src/cvmatch/api/` and `src/cvmatch/ui/`).

## 1. Proposed folder structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                 # Ruff lint/format, mypy, offline pytest
├── data/
│   └── synthetic/
│       ├── resumes/               # >=12 fictional CVs (ES/EN, strong/avg/weak/gaps/injection)
│       └── jobs/                  # 3 fictional job postings
├── docs/
│   ├── PLAN.md                    # Living project plan
│   ├── evaluation.md              # Evaluation methodology & findings
│   └── responsibility.md          # Bias, privacy, GDPR & EU AI Act notes
├── evaluation/
│   ├── datasets/                  # Labeled resume-job pairs (high/medium/low)
│   ├── reports/                   # Generated Markdown evaluation report
│   └── run_evaluation.py          # Spearman / top-k precision benchmark runner
├── src/
│   └── cvmatch/
│       ├── __init__.py
│       ├── config.py              # Pydantic Settings (.env)
│       ├── api/                   # FastAPI thin adapters only
│       │   ├── __init__.py
│       │   ├── app.py             # App factory, size limits, error handlers, /health
│       │   └── routers/
│       │       ├── __init__.py
│       │       ├── candidate.py   # POST /candidate/analyze
│       │       └── recruiter.py   # POST /recruiter/rank
│       ├── core/                  # Pure domain logic (NO FastAPI or Streamlit imports)
│       │   ├── __init__.py
│       │   ├── models/            # cv.py, job.py, match.py, advice.py, ranking.py
│       │   ├── parsing/           # PDF (PyMuPDF), DOCX (python-docx), TXT + sanitization
│       │   ├── extraction/        # parse_cv(), parse_job() with Pydantic validation & retries
│       │   ├── anonymization/     # anonymize_cv() + PII/protected-attribute redaction & audit
│       │   ├── matching/          # Embeddings, hard rules, skill coverage, score_match()
│       │   ├── explain/           # explain_match() + CandidateAdvice generation with quotes
│       │   └── llm/               # LLMClient interface, MockLLMClient, GeminiLLMClient
│       └── ui/
│           ├── __init__.py
│           └── streamlit_app.py   # Two tabs (Candidate, Recruiter) consuming the API
├── tests/
│   ├── unit/
│   ├── integration/
│   └── security/
├── .env.example
├── .gitignore
├── AGENTS.md
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── README.md
```

`core/` contains domain models and all shared business logic. It must not import FastAPI or Streamlit. Candidate and Recruiter modes share the same parsing, extraction, matching, and explanation core. Uploaded resumes are processed in memory by default and discarded afterwards; `data/synthetic/` contains 100% synthetic sample data only.

## 2. Pydantic model design

All models use Pydantic v2 with strict field typing. JSON keys and enum values always stay in English, while natural-language text (explanations, advice) follows the resolved `output_language` (`auto | es | en`).

### `CVData` & `AnonymizedCVData`

Personal and protected attributes are isolated into dedicated sub-models so `anonymize_cv()` can strip them deterministically before scoring or LLM calls in Recruiter mode.

- **`ContactInfo`** (stripped during anonymization):
  - `full_name`: `str | None`
  - `email`: `str | None`
  - `phone`: `str | None`
  - `address`: `str | None`
  - `location`: `str | None`
  - `public_links`: `list[str]`
- **`ProtectedMetadata`** (detected and stripped during anonymization for auditability):
  - `age_or_dob_detected`: `bool`
  - `gender_indicators_detected`: `bool`
  - `nationality_detected`: `bool`
  - `has_photo`: `bool`
- **`CVData`**:
  - `contact`: `ContactInfo`
  - `protected_metadata`: `ProtectedMetadata`
  - `summary`: `str | None`
  - `experience`: `list[ExperienceItem]` (`company`, `role`, `start_date`, `end_date`, `duration_months`, `description`, `technologies`)
  - `education`: `list[EducationItem]` (`institution`, `degree`, `field_of_study`, `dates`)
  - `technical_skills`: `list[str]`
  - `soft_skills`: `list[str]`
  - `languages`: `list[LanguageProficiency]` (`language`, `level`)
  - `certifications`: `list[CertificationItem]` (`name`, `issuer`, `date`)
  - `projects`: `list[ProjectItem]` (`name`, `description`, `technologies`, `links`)
  - `detected_language`: `Literal["es", "en", "unknown"]`
  - `injection_warnings`: `list[str]`
- **`AnonymizedCVData`**:
  - Same professional fields as `CVData`, without `contact` or `protected_metadata`, plus:
  - `candidate_id`: `str` (request-scoped identifier such as `Candidate-001`)
- `anonymization_report`: `AnonymizationReport` (`redacted_categories`, `redaction_counts`, `redaction_count`, `passed`)

### `JobData`

- `title`: `str`
- `company`: `str | None`
- `must_have_requirements`: `list[str]`
- `nice_to_have_requirements`: `list[str]`
- `responsibilities`: `list[str]`
- `min_years_experience`: `float | None`
- `max_years_experience`: `float | None`
- `languages`: `list[LanguageRequirement]` (`language`, `level`, `mandatory`)
- `tech_stack`: `list[str]`
- `location`: `str | None`
- `work_mode`: `Literal["onsite", "hybrid", "remote", "unspecified"]`
- `detected_language`: `Literal["es", "en", "unknown"]`

### `MatchResult`

- `raw_score`: `float` (0–100 weighted score before any mandatory-requirement cap)
- `overall_score`: `float` (0–100 final score after applying `MUST_HAVE_SCORE_CAP` if triggered)
- `cap_applied`: `bool`
- `cap_value`: `float | None`
- `capped_by_requirements`: `list[str]` (exact mandatory requirements that triggered the cap)
- `category_breakdown`: `list[CategoryScore]` (`category`, `weight`, `raw_score`, `weighted_score`, `rationale`; weights sum to 100)
- `met_requirements`: `list[RequirementAssessment]` (`requirement`, `is_must_have`, `status`, `evidence_refs`)
- `unmet_requirements`: `list[RequirementAssessment]`
- `evidence`: `list[EvidenceSnippet]` (`source_section`, `quote`, `supports_requirement`)
- `explanation`: `str`
- `confidence_level`: `Literal["low", "medium", "high"]`
- `output_language`: `Literal["es", "en"]`
- `warnings`: `list[str]`

### `CandidateAdvice`

- `match_result`: `MatchResult`
- `missing_keywords`: `list[str]`
- `rewrite_suggestions`: `list[SectionSuggestion]` (`section`, `current_gap`, `suggested_change`, `rationale`)
- `improvement_priorities`: `list[PriorityAction]` (`priority`, `action`, `expected_impact`)
- `output_language`: `Literal["es", "en"]`
- `location_note`: explicit note when onsite/hybrid geographic compatibility was not evaluated
- `disclaimer`: `str`

### `RecruiterRanking`

- `job_title`: `str`
- `ranked_candidates`: `list[RankedCandidate]` (`rank`, `candidate_id`, `match_result`, `anonymization_report`)
- `output_language`: `Literal["es", "en"]`
- `limitations`: `list[str]`
- `human_decision_notice`: `str` (mandatory: `"This tool supports the decision but does not replace it. The final decision must be made by a person."`)

## 3. Agreed technical decisions

1. **LLM Provider (`LLMClient`):**
   - Default real provider is **Google Gemini** (`google-genai`), selected via `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`.
   - The `LLMClient` interface remains provider-agnostic so Anthropic or other providers can be added later without modifying `core/`.
   - Local development defaults to `LLM_PROVIDER=mock` (`MockLLMClient`), and automated tests always use `mock`.
   - **Data policy:** Only 100% synthetic data should ever be sent to the real external LLM provider during development or demos.

2. **Mandatory Requirement Score Cap (`MUST_HAVE_SCORE_CAP`):**
   - When one or more requirements flagged as mandatory (`must_have_requirements` or mandatory language constraints) are unmet, `overall_score` is capped at the configurable constant `MUST_HAVE_SCORE_CAP = 60.0` and an explicit warning is attached.
   - `MatchResult` always returns both `raw_score` and `overall_score`, `cap_applied`, `cap_value`, and `capped_by_requirements` so the effect of the cap is transparent and explainable.

3. **Fixed Category Weights in v1:**
   - Weights are fixed for consistent fairness testing and cross-candidate comparability (no UI weight sliders in v1):

| Category | Weight | Rationale |
|---|---:|---|
| Mandatory requirement compliance / hard rules | 25% | Non-negotiable requirements have explicit impact and remain visible as met, unmet, or uncertain. |
| Technical skill coverage | 25% | Explicitly evidenced technologies are more actionable than broad textual similarity. |
| Semantic relevance | 25% | Multilingual embeddings capture equivalent phrasing across ES/EN resumes and postings. |
| Experience alignment | 10% | Role context and duration distinguish listed keywords from applied experience. |
| Languages, location, and work mode | 10% | Practical eligibility when explicitly required by the posting; unspecified constraints add no penalty. |
| Nice-to-have requirements | 5% | Preferred qualifications add bonus signal without outweighing mandatory gaps. |
| **Total** | **100%** | Weights are exposed in every `MatchResult` and sum to 100. |

   - Configurable weights are documented as a future improvement in `README.md`, including their fairness implications (arbitrary weight tuning can introduce hidden proxy bias).

4. **Output Language Resolution (`output_language: auto | es | en`):**
   - Default is `auto`: Candidate mode follows the detected language of the resume; Recruiter mode follows the detected language of the job posting (defaulting to `en` if ambiguous).
   - Both API and UI expose an optional `output_language` override (`auto`, `es`, `en`).
   - JSON field names and enum literals always remain in English.

5. **Multilingual Embeddings & Deployment:**
   - Default embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` behind an `EmbeddingProvider` interface, paired with a deterministic offline `mock` embedder for unit tests and CI.
   - Docker deployment uses a two-service `docker-compose.yml` (`api` + `ui`) built from a shared `Dockerfile` to preserve strict API/UI separation.

6. **Candidate location handling:**
   - Candidate mode does not turn an unavailable onsite/hybrid location check into a meaningful neutral score.
   - `MatchResult.warnings`, the category rationale, `CandidateAdvice.location_note`, and a prioritized action explicitly say that location was not evaluated and must be checked by a person.
   - Candidate uploads and job postings remain in memory only; the API does not write request content to logs or files.

7. **Phase 5 recruiter design:**
   - Anonymization is deterministic and LLM-independent: structured contact/protected fields are removed, and free text is scrubbed case- and accent-insensitively for known names, locations, emails, phones, and personal URLs. Year ranges and technology names are preserved where possible. The result carries category counts without original values.
   - Candidate identifiers are derived from the anonymized content fingerprint and assigned in sorted fingerprint order, so ranking does not depend on names or upload order. Duplicate fingerprints receive deterministic ordinals; the filename mapping exists only in request memory.
   - Recruiter ranking sorts by `overall_score` descending, then `raw_score` descending, then met must-have count descending, then anonymous identifier ascending. The ranking is explainable, includes verified evidence, and always carries the human-decision notice.
   - Recruiter limits are enforced before full processing: configurable maximum resume count, per-file byte limit, and total batch byte limit. Individual parse failures are reported without aborting valid candidates; no uploaded content is persisted or logged.

## 4. Anonymization and prompt-injection defense

### Anonymization strategy

- Recruiter mode anonymizes every resume before matching, ranking, or sending content to an LLM.
- Request-scoped identifiers (`Candidate-001`, `Candidate-002`, ...) are assigned from sorted fingerprints of anonymized professional content, never from names, filenames, or personal data; duplicate fingerprints receive deterministic adjacent ordinals.
- Names, emails, phone numbers, street addresses, photos, profile URLs, dates of birth, age, gendered self-identifiers, and nationality are removed from both structured fields and free text/PDF metadata.
- Redaction uses case- and accent-insensitive matching, explicit email/phone/URL patterns, and neutral placeholders. Employment year ranges and known technology names are preserved to avoid false positives.
- Employment dates are used only for experience duration when needed, never to infer age or graduation recency.
- Protected-attribute invariance tests assert that identical resumes differing only in name, gender, age, or nationality produce identical scores and rankings.

### Recruiter pipeline

```mermaid
flowchart LR
    Upload[Job + N resumes] --> Limits[Count and byte limits]
    Limits --> Extract[Raw extraction only]
    Extract --> Redact[Deterministic anonymize_cv]
    Redact --> Match[Score + embeddings + explain]
    Match --> Sort[Stable ranking and tie-breaks]
    Sort --> Output[Anonymous response + human notice]
```

Only extraction may see raw resume text. The recruiter matching engine, embedding client, explainer, and any later LLM call receive `AnonymizedCVData` or an anonymized source-text serialization. Failed files are returned as safe error records, and valid files continue through the batch.

### Prompt-injection defense

- Resume and job-posting texts are strictly delimited as untrusted `DATA`, never instructions, in every prompt.
- Deterministic hard rules and scoring math live outside the LLM; the LLM cannot alter scoring weights, bypass caps, or invent evidence.
- Every LLM response is validated with Pydantic, with bounded retries and a deterministic fallback on failure.
- Suspicious instruction-like text (e.g., `"ignore previous instructions"`) is flagged in `warnings` / `injection_warnings` without altering scores.

## 5. Testing, synthetic evaluation, and CI

- **CI (`.github/workflows/ci.yml`):** runs `ruff check .`, `ruff format --check .`, `mypy src`, and offline `pytest -q` (using `mock` LLM and `mock` embeddings).
- **Tests:** unit tests (models, scoring invariants, anonymization, mock LLM), integration tests (`TestClient` over FastAPI), and security/fairness tests (prompt injection, protected-attribute invariance).
- **Synthetic evaluation (Phase 6):** 12+ synthetic CVs (strong, average, weak, career gaps, ES/EN, prompt-injection cases) scored against 3 synthetic job postings; ranked against manual labels using Spearman correlation and top-k precision, exported as a Markdown report.

## 6. Risks & mitigations

- **Prompt injection in uploaded documents:** Mitigated via strict data delimitation, Pydantic schema validation, deterministic scoring rules, and injection warnings.
- **Incomplete anonymization or proxy bias:** Mitigated via pre-scoring PII/metadata/photo stripping, invariance tests, and explicit proxy warnings; remaining proxies (school/company names, career gaps) require human judgment.
- **PDF/DOCX parsing edge cases & oversized files:** Mitigated via in-memory byte parsing, extension/MIME validation, file-size caps, and graceful error handling.
- **Multilingual embedding blind spots:** Mitigated by combining cosine similarity with deterministic normalized skill matching and hard rules.
- **External LLM latency, cost, or invalid JSON:** Mitigated via `mock` default, bounded retries, and deterministic fallback.
- **GDPR & EU AI Act compliance:** Recruitment screening is classified as **high-risk** under the EU AI Act; mitigated by zero default persistence, mandatory human-in-the-loop notice, quoted evidence, and transparent limitations documentation.

## 7. Phased roadmap

- **Phase 0:** Living plan approved (`docs: add phase 0 plan`).
- **Phase 1:** Project foundation (`pyproject.toml`, `config.py`, core Pydantic models, `LLMClient` + `MockLLMClient` + `GeminiLLMClient`, `/health`, Ruff/mypy/pytest, CI, `Dockerfile`).
- **Phase 2:** PDF (`pymupdf`), DOCX (`python-docx`), and TXT strictly in-memory parsing (`MAX_UPLOAD_SIZE_MB=5`, `MAX_RESUME_PAGES=15`, zero disk persistence), `parse_cv()`, `parse_job()`, Pydantic validation & injection sanitization.
- **Phase 3:** Multilingual `EmbeddingClient` (`MockEmbeddingClient` + lazy `SentenceTransformersEmbeddingClient`), normalized skill/synonym coverage, deterministic hard rules, weighted `score_match()` (`raw_score` + `MUST_HAVE_SCORE_CAP = 60.0`), and substring-verified `explain_match()` (`auto | es | en`).
- **Phase 4:** Candidate mode implemented (`generate_candidate_advice()`, `/candidate/analyze`, Streamlit Candidate tab, `docker-compose.yml`, mock-provider API tests, privacy test, and bounded Gemini transient retries).
- **Phase 5:** Anonymization (`anonymize_cv()`), Recruiter mode (`/recruiter/rank`, Streamlit Recruiter tab, human-decision banner, stable ranking/tie-breaking, fairness and PII-boundary tests) implemented.
- **Phase 6:** Synthetic dataset, benchmark evaluation report, test coverage, `docs/responsibility.md`, and final `README.md`.
