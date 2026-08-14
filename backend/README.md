# EvidenceLens API

The v0.3 backend provides persisted documents, configurable hybrid retrieval,
optional cited generation, and answer verification.

## Capabilities

- FastAPI and Pydantic request/response contracts
- SQLite persistence for document metadata and traceable chunks
- TXT, Markdown, and text-based PDF parsing
- BM25 lexical, vector, and weighted hybrid retrieval
- Offline hashing-vector baseline
- OpenAI-compatible embedding provider with an in-memory cache
- Optional OpenAI-compatible cited-answer provider
- Safe provider fallbacks and explicit low-evidence refusal
- Citation validity, factual-sentence coverage, and lexical-support checks
- Duplicate-content idempotency, 5 MB upload limit, and file allowlist

Only extracted text is persisted. Uploaded file bytes are not retained.

## Run

From the repository root:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

The API documentation is available at `http://127.0.0.1:8000/docs`.

The offline baseline needs no model credentials. To enable semantic embeddings
or LLM generation, use the variables documented in `.env.example`. Embedding
and chat endpoints can be configured separately; this matters because chat-only
providers such as DeepSeek do not provide the embedding endpoint used here.

## Query modes

`POST /v1/query` accepts:

- `retrieval_mode`: `lexical`, `vector`, or `hybrid`
- `answer_mode`: `extractive` or `llm`

If a configured model endpoint fails, retrieval falls back to lexical BM25 and
generation falls back to the extractive answer builder. The response metrics
state which path actually ran.

## Test and evaluate

```powershell
Set-Location backend
.venv/Scripts/python -m pytest
.venv/Scripts/python -m scripts.evaluate
```

The default database is `backend/data/evidence_lens.db`. Set
`EVIDENCE_LENS_DB` to override it.
