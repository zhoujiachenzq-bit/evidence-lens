# EvidenceLens

EvidenceLens is an evidence-first RAG portfolio project. It retrieves traceable
document chunks, builds an extractive answer with inline citations, and verifies
that every citation points to retrieved evidence.

![EvidenceLens social preview](public/og.png)

## Version history

| Release | Focus | Main evidence |
| --- | --- | --- |
| `v0.1.0` | Deterministic browser RAG baseline | Chunking, BM25 retrieval, citations, refusal, Recall@K/MRR |
| `v0.2.0` | Python service and persistence | FastAPI, Pydantic, SQLite, TXT/Markdown/PDF parsing, API tests |

The hosted browser preview is currently owner-only. The complete source,
tests, local run instructions, and version history are public in this
repository.

## Why this project

Current AI application roles repeatedly ask for Python engineering, document
parsing, RAG, retrieval evaluation, APIs, testing, Docker, and deployment.
EvidenceLens is designed as a four-week learning project that makes those skills
observable instead of presenting course knowledge as production experience.

## Current vertical slices

### Browser demo (v0.1)

- Local-first Chinese and English tokenization
- Paragraph and sentence-aware chunking
- BM25-style lexical retrieval
- Extractive grounded answers with `【n】` citations
- Explicit refusal when evidence is weak
- Citation and evidence verification checks
- Retrieval evaluation with Recall@K and MRR
- Interactive browser demo with paste-your-own-text support
- Unit tests for tokenization, chunking, ranking, citations, and refusal

No document is uploaded by the hosted browser demo. It keeps pasted text in
memory only.

### Python service (v0.2)

- FastAPI and Pydantic request/response contracts
- SQLite persistence for document metadata and chunks
- TXT, Markdown, and text-based PDF parsing
- Document listing, deletion, upload, and query endpoints
- Duplicate-content idempotency through SHA-256
- A 5 MB upload limit and narrow file-type allowlist
- Generated OpenAPI documentation
- Unit and API integration tests with temporary databases

The Python service is currently a local development service. It persists only
extracted text; uploaded file bytes are not retained. The hosted demo does not
send data to this service.

## Baseline result

The current five-case synthetic evaluation set scores:

- Recall@3: `1.000`
- MRR: `0.900`
- TypeScript/browser tests: `8/8` passing
- Python/backend tests: `11/11` passing

This is a development baseline, not a claim of production quality. The dataset
is deliberately small and will be expanded with ambiguous, adversarial, and
real-document questions before semantic retrieval is added.

## Run

```bash
pnpm install
pnpm dev
```

Core retrieval tests can run with Node 24 without installing frontend packages:

```bash
node --test tests/rag.test.ts
node scripts/evaluate.ts
```

Run the Python service:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

Its OpenAPI interface is available at `http://127.0.0.1:8000/docs`.

## Four-week roadmap

### Week 1: reliable retrieval core

- Finish the deterministic vertical slice
- Add an evaluation dataset with Recall@K and MRR
- Record baseline retrieval quality and failure cases

### Week 2: Python service

- Completed: FastAPI backend with Pydantic contracts
- Completed: TXT, Markdown, and text-based PDF parsing
- Completed: SQLite document and chunk persistence
- Completed: API and integration tests

### Week 3: semantic RAG and verifier

- Add provider-agnostic embeddings and vector search
- Compare lexical, vector, and hybrid retrieval
- Add an optional LLM adapter for cited synthesis
- Add a verifier that checks citation coverage and unsupported claims

### Week 4: delivery evidence

- Add Docker, CI, structured logs, and deployment
- Publish an architecture diagram and evaluation report
- Record a short demo video
- Write an honest project retrospective with known limitations

## Known limitations

- V0.2 still uses lexical retrieval rather than semantic embeddings.
- Chinese tokenization uses characters and bigrams, not a production segmenter.
- The answer builder is extractive and deterministic; it is not yet connected to
  an LLM.
- PDF support extracts embedded text only; scanned documents require future OCR.
- SQLite is local and single-instance. The hosted demo is not connected to it.
- There is no authentication, authorization, or multi-user isolation.
- Confidence is a transparent retrieval heuristic, not a calibrated probability.

These limitations are intentional and documented. Each roadmap step should add a
measurable capability rather than hide missing engineering behind a chat UI.
