# EvidenceLens

EvidenceLens is an evidence-first RAG portfolio project. It compares lexical,
vector, and hybrid retrieval; produces answers with traceable citations; and
checks whether factual sentences are covered by valid evidence references.

![EvidenceLens social preview](public/og.png)

## Version history

| Release | Focus | Main evidence |
| --- | --- | --- |
| `v0.1.0` | Deterministic browser RAG baseline | Chunking, BM25 retrieval, citations, refusal, Recall@K/MRR |
| `v0.2.0` | Python service and persistence | FastAPI, Pydantic, SQLite, TXT/Markdown/PDF parsing, API tests |
| `v0.3.0` | Hybrid RAG and answer verification | Provider-agnostic embeddings, vector/hybrid ranking, optional cited LLM generation, citation coverage checks |

The hosted browser demo stays local-first: pasted text remains in browser memory.
Its vector mode uses a deterministic hashing baseline so the behavior is
reproducible and does not pretend to be semantic. The Python API can use a real
OpenAI-compatible embedding endpoint when configured.

## Why this project

AI application roles repeatedly ask for Python engineering, document parsing,
RAG, retrieval evaluation, APIs, testing, deployment, and the ability to explain
failure boundaries. EvidenceLens turns those requirements into observable,
tested capabilities instead of presenting course knowledge as production
experience.

## Current vertical slices

### Browser demo

- Local-first Chinese and English tokenization
- Paragraph and sentence-aware chunking
- BM25 lexical retrieval
- Deterministic hashing-vector retrieval
- Weighted hybrid ranking with visible score components
- Extractive grounded answers with inline citations
- Explicit refusal when evidence is weak
- Citation validity, factual-sentence coverage, and lexical support checks
- Recall@K and MRR evaluation
- Paste-your-own-text support without upload or persistence

### Python API

- FastAPI and Pydantic request/response contracts
- SQLite persistence for document metadata and chunks
- TXT, Markdown, and text-based PDF parsing
- `lexical`, `vector`, and `hybrid` retrieval modes
- Cached, provider-agnostic embedding interface
- Offline hashing-vector fallback requiring no API key
- Optional OpenAI-compatible semantic embeddings
- Optional OpenAI-compatible LLM generation constrained to numbered evidence
- Automatic fallback to lexical retrieval or extractive answers on provider errors
- Citation coverage and unsupported-claim heuristics
- Generated OpenAPI documentation and API integration tests

## Evaluation baseline

The current five-case synthetic dataset produces:

| Retrieval mode | Browser Recall@3 / MRR | Python Recall@3 / MRR |
| --- | ---: | ---: |
| BM25 lexical | `1.000 / 0.900` | `1.000 / 0.900` |
| Hashing vector | `1.000 / 0.900` | `1.000 / 1.000` |
| Hybrid | `1.000 / 0.900` | `1.000 / 0.900` |

This is a small development baseline, not a production-quality claim. The
hashing-vector result measures a deterministic offline implementation, not a
semantic model. A larger ambiguous and adversarial dataset is still required.

## Run

```bash
pnpm install
pnpm dev
```

Core browser tests and evaluation:

```bash
node --test tests/rag.test.ts tests/evaluation.test.ts
node scripts/evaluate.ts
```

Run the Python service:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI interface. Copy
`backend/.env.example` to your preferred local environment configuration if you
want semantic embeddings or LLM generation. Never commit real API keys.

Example query:

```json
{
  "question": "为什么答案必须附带引用？",
  "top_k": 3,
  "retrieval_mode": "hybrid",
  "answer_mode": "extractive"
}
```

## Roadmap

### Completed

- v0.1: deterministic retrieval, citations, refusal, and evaluation
- v0.2: Python API, persistence, parsers, and integration tests
- v0.3: configurable embeddings, vector/hybrid comparison, optional cited LLM
  answers, and stricter answer verification

### Next: delivery evidence

- Add Docker and continuous integration
- Expand the evaluation set with ambiguous, adversarial, and real-document cases
- Add structured logs and latency/error summaries
- Publish an architecture diagram and evaluation report
- Record a short demo and write an honest engineering retrospective

## Known limitations

- The hosted demo uses hashing vectors rather than a semantic embedding model.
- Embeddings are cached in memory and are recomputed after a service restart.
- The current hybrid ranker uses a fixed weighted fusion rather than a learned
  reranker.
- The support verifier uses citation coverage and lexical overlap heuristics; it
  cannot prove factual entailment.
- PDF support extracts embedded text only; scanned documents require OCR.
- SQLite is local and single-instance, with no authentication or user isolation.
- Confidence is a transparent retrieval heuristic, not a calibrated probability.

These boundaries are intentional and documented. Each release adds a measurable
capability rather than hiding missing engineering behind a chat interface.
