---
title: AI Legal Advisor India
emoji: ⚖️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
---

# AI Legal Advisor — India

![CI](https://github.com/k-satyam215/legal-ai/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Stack:** FastAPI · FAISS + BM25 hybrid retrieval · retrieval-only (hosted default), optional Groq or local Ollama/vLLM · LLM Guard · Redis (optional) · Streamlit

A source-grounded legal-information prototype for Indian law: Hindi/Hinglish-aware intent handling, multi-turn chat memory, template-based notice drafts, a case-preparation checklist, and layered prompt-injection defenses. Legal responses require retrieved context and expose source references; an intent label is not legal authority.

> Informational tool only — not a substitute for advice from a qualified advocate.

---

## Architecture

```
Client (Streamlit / curl)
        │
        ▼
FastAPI  ── middleware: body-size cap → rate limit → security headers
        │
        ├─ sanitize + ML injection scan (LLM Guard) on /ask, /deep-ask, /chat, /generate-notice
        │
        ▼
classifier_v2 ─► smart_retriever (FAISS dense + BM25 sparse, section-preferring re-rank)
        │
        ├─ no retrieved evidence ─► abstain
        │
        ▼
legal_advisor_v2 / chat_engine ─► Groq or local OpenAI-compatible LLM ─► answer + retrieved sources
        │
        └─ response cache disabled by default (optional opt-in)
```

## Folder structure

```
legal-ai/
├── main.py                      FastAPI app, middleware (body cap, rate limit, headers, CORS)
├── backend/
│   ├── api/                     routes.py, schemas.py
│   ├── core/
│   │   ├── cache.py             optional Redis/in-memory response cache
│   │   ├── config.py
│   │   ├── injection_scanner.py LLM Guard (DeBERTa) prompt-injection scanner, fail-open
│   │   ├── llm.py               Groq or local OpenAI-compatible client
│   │   ├── prompts.py           Strict, tag-delimited prompts
│   │   ├── rate_limit.py        In-memory sliding-window limiter
│   │   └── security.py          Sanitization, tag neutralization, regex heuristic
│   ├── rag/                     chunking, loader, retriever (FAISS + BM25)
│   ├── services/                notice_generator.py, timeline_generator.py
│   └── v2/                      chat_engine, classifier, legal_advisor, memory,
│                                query_understanding, router, smart_retriever
├── data_pipeline/               scrapers, cleaning, chunking, embeddings, index build, eval
├── frontend/app.py              Streamlit UI
├── tests/                       pytest suite (LLM, FAISS and the ML scanner are mocked)
├── .github/workflows/           ci.yml (lint, test, Docker build), hf-deploy.yml
├── Dockerfile · Dockerfile.backend · Dockerfile.frontend · docker-compose.yml
└── requirements.txt
```

## Setup

### Local

```bash
# 1. Data files (built by data_pipeline/ or downloaded at deploy time):
#    backend/rag/faiss_index.index, faiss_index_metadata.json,
#    faiss_index_offsets.npy, bm25_index.pkl

cp .env.example .env          # set GROQ_API_KEY
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
cd frontend && streamlit run app.py
```

### Docker

```bash
cp .env.example .env          # set GROQ_API_KEY
docker compose up --build
# Backend  → http://localhost:8000      Frontend → http://localhost:8501
```

## Testing

```bash
pip install -r requirements.txt
pytest -q
pytest --cov=backend --cov-report=term-missing
```

All LLM, FAISS and LLM Guard model calls are mocked, so the suite needs no API key, index, or model download. `tests/conftest.py` sets `ENABLE_ML_INJECTION_SCAN=false` so the ~700MB model is never loaded in tests; `tests/test_injection_scanner.py` exercises the scanner and the API gate with a stub model.

CI (GitHub Actions) runs ruff, the test suite with coverage, and Docker image builds. Lint is currently advisory (it does not fail the build).

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/v2/ask` | Source-grounded legal information; abstains when evidence is missing |
| POST | `/api/v2/deep-ask` | Deep analysis with scenarios and strategy |
| POST | `/api/v2/chat` | Multi-turn chat with retrieval and session memory |
| POST | `/api/v2/classify-case` | Classify a query into a case type |
| POST | `/api/v2/generate-notice` | Legal notice text (optional `pdf_base64`; decode as PDF bytes) |
| POST | `/api/v2/timeline` | General case-preparation checklist without estimated legal deadlines |
| GET | `/health` | FAISS, cache, memory and rate-limit status |
| GET | `/metrics` | Request counters |
| GET | `/docs` | Swagger UI |

```bash
curl -X POST http://localhost:8000/api/v2/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "mera phone kho gaya kya karun", "history": []}'
```

## Features

| Feature | Detail |
|---|---|
| Hybrid retrieval | FAISS dense + BM25 sparse, with a boost for chunks that carry statute section numbers |
| Intent expansion | Hinglish issue terms improve retrieval queries; intent labels do not insert fixed legal claims |
| Grounded answers | Legal authorities are constrained to retrieved passages and source references are returned |
| Criminal-law crosswalk | Explicit IPC/BNS and CrPC/BNSS section mapping questions use the NCRB correspondence tables and cite the source; the table is marked “For Reference only” |
| Chat | Multi-turn memory and follow-up detection with retrieval on each turn; missing evidence triggers abstention |
| Response cache | Disabled by default because shared caching can retain legal facts; opt in only after a privacy/isolation review |
| Languages | English, Hindi and Hinglish queries |

## Privacy, local model, fine-tuning and quality evaluation

Common phone, email, PAN/Aadhaar and labelled case/account references are masked before prompts. Names, exact addresses and unusual identifiers cannot be detected reliably, so the UI asks users to omit them. Notice drafts are assembled on the app server from the supplied fields without an external model call. The hosted image defaults to retrieval-only mode. Use a loopback Ollama/vLLM provider for local-only prompts. Shared response caching is off unless `ENABLE_RESPONSE_CACHE=true`; do not enable it for public multi-user use without tenant isolation and a privacy review.

The hosted Docker image defaults to `LLM_PROVIDER=retrieval`. It needs no inference API key and makes no paid inference calls. Chat and Quick Analysis surface candidate passages, while supported NCRB section lookups return deterministic answers. Deep Analysis presents sources for review and does not infer legal outcomes, deadlines or strategies. The Docker image uses the existing Space and dataset; availability remains subject to hosting limits. For local experiments, serve a compatible model through Ollama or vLLM, then set `LLM_PROVIDER=ollama`, `LLM_MODEL=<served-model-name>`, and `LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1` in `.env`. Keep inference bound to loopback. A separate Kaggle experiment trained a Qwen2.5-1.5B QLoRA adapter for NCRB criminal-law crosswalk lookup; it is not integrated into this app or published as a model. The measured result and limitations are recorded in [`training/QLORA_CROSSWALK_RESULTS.md`](training/QLORA_CROSSWALK_RESULTS.md). It does not establish legal accuracy.

The live `data_pipeline/evaluation/eval_v2.py` is an integration smoke check. Its eight examples, keyword-hit rate and required-field checks are not legal-accuracy evidence. See `data_pipeline/evaluation/QUALITY_EVAL.md` and `quality_eval.py` for manually annotated saved outputs, and `prepare_splits.py` for source-disjoint data splitting.

`data_pipeline/evaluation/criminal_law_crosswalk_test_300.jsonl` is a 300-query, source-table-derived **section-crosswalk test set** (150 BNS↔IPC and 150 BNSS↔CrPC), [published on Hugging Face](https://huggingface.co/datasets/Satyam970/legal-ai-criminal-law-crosswalk). It tests lookup against NCRB tables only; it is not a general legal-accuracy benchmark. The source tables say “For Reference only,” and the rows are machine-extracted, not independently reviewed by an advocate. See the [dataset card](data_pipeline/evaluation/CROSSWALK_DATASET_CARD.md). The application now uses the same source-derived table for explicit mapping questions and attaches the NCRB citation.

`training/notebooks/legal-ai-qwen25-qlora-crosswalk.ipynb` is the reproducible Kaggle QLoRA experiment. It removes all 300 test pairs from training, evaluates base and adapted Qwen2.5-1.5B-Instruct on the same test queries, and exports raw predictions and run metadata. Kaggle Version 4 completed successfully: base scored 0/300 exact pairs; QLoRA scored 43/300 (14.33%). The adapter is saved in the Kaggle notebook's Output tab, but is not shipped with this repository and is not used by the live application. See [`training/KAGGLE_RUN_GUIDE.md`](training/KAGGLE_RUN_GUIDE.md) and [`training/QLORA_CROSSWALK_RESULTS.md`](training/QLORA_CROSSWALK_RESULTS.md). This task-specific experiment uses machine-extracted reference-table rows and does not replace the separate approved-Q&A workflow in `training/train_qlora.py`.

| Evaluation | Result |
|---|---|
| Automated repository suite | See current GitHub Actions run; tests use mocks for external model/index calls |
| 300-query criminal-law crosswalk set | Generated from NCRB tables; crosswalk lookup unit tests run locally |
| Base vs QLoRA, 300 NCRB crosswalk pairs | Base 0/300 exact; QLoRA 43/300 exact (14.33%). QLoRA parse coverage and reference-only caveat rate were each 300/300. This is a narrow table-lookup result, not legal accuracy. |
| RAG vs QLoRA+RAG; independently reviewed legal Q&A | Not run; the crosswalk test does not measure general legal reasoning or citation correctness |
| Kaggle T4 single-run generation speed | Base 0.809 s/query, 63.64 generated tokens/s; QLoRA 1.228 s/query, 36.12 generated tokens/s. Not a serving benchmark. |

Before claiming legal-accuracy results, obtain independent legal review, freeze a separate source-disjoint Q&A set, and report correctness/completeness, citation support, unsupported-claim rate, abstention, latency, hardware, model/index hashes, and reviewer agreement. Keyword match or an LLM judge alone cannot establish legal accuracy.

## Security

| Layer | Detail |
|---|---|
| **Prompt-injection scanning** | LLM Guard's DeBERTa `PromptInjection` classifier runs on `/ask`, `/deep-ask`, `/chat` and `/generate-notice` input before any LLM call; hits return `400` (or a refusal reply in chat). Layered with a regex heuristic and tag-delimited prompts (`<user_query>`, `<retrieved_context>`) whose angle brackets are neutralized so input cannot forge a boundary. |
| **Fail-open by design** | If the model cannot load (memory limits, download failure) or `ENABLE_ML_INJECTION_SCAN=false`, the scanner reports "clean" and the regex + tag-fencing layers still apply, so a constrained deployment never goes down because of this optional layer. |
| **Rate limiting** | In-memory sliding window on `/api/v2/*` (default 30 req / 60 s per client IP), `429` + `Retry-After`. Tracked-key table is capped. |
| **Request size cap** | Bodies declaring more than `MAX_BODY_BYTES` (1 MB) get `413` before parsing. |
| **Per-session isolation** | `/chat` mints a random `session_id` server-side when the client omits one. |
| **Input validation** | Pydantic length limits, control characters stripped, `notice_type` allow-list. |
| **Security headers** | `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`. |
| **Strict CORS** | Origins from `ALLOWED_ORIGINS`; `GET`/`POST` only; `Content-Type` header only. |
| **PDF-injection guard** | Notice text is HTML/XML-escaped before ReportLab. |
| **No secret leakage** | Exceptions are logged server-side; clients get a generic message plus `request_id`. |
| **XSS-safe frontend** | Dynamic text is escaped before `unsafe_allow_html`. |
| **Non-root containers** | All Dockerfiles drop to an unprivileged user. |

### Known limitations

- Rate limiting is per-process and in-memory. Behind several replicas each worker limits independently; back it with Redis for a multi-instance deployment.
- The limiter keys on the first `X-Forwarded-For` entry, which a client can set. Deploy behind a trusted proxy that overwrites the header, or switch to the last entry added by your proxy.
- ML injection detection is probabilistic; it reduces risk but is not a guarantee. It is one layer, not the only one.
- Corpus coverage, amendments, state-specific rules, source licensing and qualified review remain operational responsibilities. A source URL alone does not establish that a passage is current or applicable.
- The eight-example smoke suite is too small to support legal-correctness claims. Maintain a separately reviewed frozen benchmark before making performance claims.

## Evidence policy and observability

The hosted mode returns an official NCRB table correspondence or excerpts from candidate
sources. Candidate passages must share at least two non-boilerplate terms with the question
and use a public HTTPS URL from the configured corpus host allowlist. This is a conservative
retrieval check. Verify the full source, date and jurisdiction independently. When no source
passes the check, the workflow abstains. The notice template and checklist do not call a model.
The optional Groq/local generation modes are outside the hosted source-only policy.

Open **Observability** to see workflow outcomes, rolling p95 latency, and JSON export.
The same workflow counters are available in FastAPI's `GET /metrics` under `workflow_telemetry`.
Structured application logs contain a fixed workflow name, decision and duration. The metrics
and events omit questions, drafts, addresses and session identifiers. Counts are per running
process and reset on restart. p95 uses the most recent 256 timed events per workflow. The
Streamlit session cap is 20 guarded requests per minute, with an additional shared ceiling of
120 per minute per process.

The offline release checks cover source URL policy, relevant and unrelated candidate passages,
crosswalk outcomes, retrieval errors, bounded concurrent telemetry, and notice draft and PDF
generation. Run `python -m pytest -q`. These checks exercise engineering behavior and do not
measure legal accuracy.

### Cross-reference release evaluation

Run `python -m data_pipeline.evaluation.crosswalk_regression` for a JSON report.
The checked-in 48 synthetic cases cover English, Hinglish, Devanagari, reverse
lookups, multiple valid rows, conflicting references, and queries outside the
correspondence feature. Expected sections are frozen from the checked-in NCRB
table snapshot. The regression test runs in the existing CI suite and checks
the returned rows, source provenance and the reference-only caveat.

This checks implementation behavior against the bundled table, including
section matching and multilingual parsing. It does not independently validate
the source table or measure general legal Q&A, FAISS recall or legal accuracy.

After a Chat, Quick Analysis or Source Review request, open **Observability →
Latest request in this session** to inspect its opaque trace ID and workflow
timings. The UI keeps the latest trace in the requesting session. Log events
share the same ID across observed spans and carry operation, decision and
duration, without request text. FastAPI groups observed spans under its
`X-Request-ID`. Aggregate metrics remain process-local.

## Guided Help

Start with the **Guided Help** tab for lost or stolen phones, payment fraud,
purchase or refund complaints, unpaid wages, or rental deposits. A short
description can suggest topics; the user confirms the guide. Mark completed
steps to see the next pending action and download a checklist that omits the
description. For issues outside the curated guides, use the legal-aid route or
source review.

These are versioned preparation and official reporting steps, not case-specific
legal conclusions. Source links and the review date are shown in the app.
References are curated at release time and do not update automatically.

### Portable cases and evaluation

In **Start a case**, use **Save case file** to download your intake and selected
checklist progress. Use **Resume a saved case** to restore it in a new session.
Case files contain the submitted notes. Keep them private. Restored cases can
run source review again against the current corpus.

Run `python -m pytest -q tests/test_case_scenarios.py` to reproduce the synthetic
English, Hinglish and Hindi intake benchmark. It checks routing, multiple
possible matches, and a general preparation plan for unmatched cases. This
benchmark does not validate case-specific legal advice or remedy selection.
