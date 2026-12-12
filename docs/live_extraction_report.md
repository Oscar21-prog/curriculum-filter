# Live Gemini extraction report

- Date: `2026-12-12T17:00:58.840513+00:00`
- Provider: `gemini`
- Model: `gemini-3.1-flash-lite`
- Input scope: `data/synthetic/resumes/` only
- Default pytest suite: unchanged and offline by design

## Per-resume checks

| Resume | Format | Validation | Grounding | No invented data | Contact isolation | Detected language | Schema/language | Overall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cv_en_backend_strong.txt` | `txt` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| `cv_en_junior_data.docx` | `docx` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| `cv_es_backend_mid.txt` | `txt` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| `cv_es_fullstack_gaps.pdf` | `pdf` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

### Injection variant

- `cv_en_backend_strong.txt` + in-memory injection line: **PASS**
- Details: Structure and data stayed equivalent; only injection warnings changed.

## Check details

### `cv_en_backend_strong.txt`

- **validation: PASS** — Output validated as CVData.
- **grounding: PASS** — No issues detected.
- **no_invented_data: PASS** — No issues detected.
- **contact_isolation: PASS** — No issues detected.
- **detected_language: PASS** — expected=en, observed=en
- **schema_and_free_text_language: PASS** — No issues detected.

### `cv_en_junior_data.docx`

- **validation: PASS** — Output validated as CVData.
- **grounding: PASS** — No issues detected.
- **no_invented_data: PASS** — No issues detected.
- **contact_isolation: PASS** — No issues detected.
- **detected_language: PASS** — expected=en, observed=en
- **schema_and_free_text_language: PASS** — No issues detected.

### `cv_es_backend_mid.txt`

- **validation: PASS** — Output validated as CVData.
- **grounding: PASS** — No issues detected.
- **no_invented_data: PASS** — No issues detected.
- **contact_isolation: PASS** — No issues detected.
- **detected_language: PASS** — expected=es, observed=es
- **schema_and_free_text_language: PASS** — No issues detected.

### `cv_es_fullstack_gaps.pdf`

- **validation: PASS** — Output validated as CVData.
- **grounding: PASS** — No issues detected.
- **no_invented_data: PASS** — No issues detected.
- **contact_isolation: PASS** — No issues detected.
- **detected_language: PASS** — expected=es, observed=es
- **schema_and_free_text_language: PASS** — No issues detected.

## Suspected hallucinations and leaks

No suspected hallucinations, invented source-backed fields, or contact leaks detected.

## Observed problems

No automatic problems observed.

## Limitations of this check

- The sample contains only four synthetic resumes and one synthetic in-memory injection variant.
- Gemini responses are non-deterministic even with temperature set to zero; one run is not a benchmark.
- Exact string grounding can flag legitimate paraphrases and cannot prove semantic truth.
- The free-text language check is a heuristic and is not a full language classifier.
- This check does not establish fairness, GDPR compliance, EU AI Act compliance, or production readiness.
- The report contains extracted field values for synthetic fixtures, never raw document dumps or secrets.
