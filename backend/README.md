# EvidenceLens API v0.4

The API persists traceable document chunks, runs lexical/vector/hybrid
retrieval, optionally generates cited answers, verifies evidence coverage, and
emits privacy-safe operational metrics.

## Providers

Set `EVIDENCE_LENS_EMBEDDING_PROVIDER` to:

- `hashing`: deterministic offline baseline; default.
- `fastembed`: lazy local `BAAI/bge-small-zh-v1.5` CPU inference.
- `openai`: OpenAI-compatible embedding endpoint.

The v0.3 endpoint variables remain compatible. If the provider selector is
unset but all OpenAI-compatible variables are present, that endpoint is used;
otherwise the service selects hashing. Provider failures fall back to lexical
retrieval and appear in query metrics.

Copy `.env.example` to a local untracked configuration when needed. DeepSeek is
supported for chat generation only; it does not provide the embedding endpoint
used by this project.

## Run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-semantic.txt
.venv/Scripts/python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for OpenAPI documentation.

## Test and evaluate

```powershell
.venv/Scripts/python -m pytest
.venv/Scripts/python -m scripts.evaluate --suite baseline
.venv/Scripts/python -m scripts.evaluate --suite all --cache-dir .model-cache
```

Only extracted text is stored. Upload bytes are discarded. The allowlist is
TXT, Markdown, and text-based PDF with a 5 MB limit.
