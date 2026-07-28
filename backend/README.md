# EvidenceLens API

The v0.2 backend turns the deterministic retrieval prototype into a tested
Python service.

## Capabilities

- FastAPI and Pydantic request/response contracts
- SQLite persistence for document metadata and chunks
- TXT, Markdown, and text-based PDF parsing
- BM25-style retrieval with traceable citations
- Explicit refusal when evidence is weak
- Duplicate-content idempotency through SHA-256
- 5 MB upload limit and a narrow file-type allowlist
- API integration tests with a temporary database

Only extracted text is persisted. Uploaded file bytes are not retained.

## Run

From the repository root:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI interface.

## Test

```powershell
Set-Location backend
.venv/Scripts/python -m pytest
.venv/Scripts/python -m scripts.evaluate
```

The default database is `backend/data/evidence_lens.db`. Set
`EVIDENCE_LENS_DB` to override it.
