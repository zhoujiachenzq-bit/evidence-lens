# EvidenceLens

EvidenceLens is an evidence-first RAG engineering portfolio. It compares
lexical, deterministic-vector, and local semantic retrieval on the same
versioned dataset; produces traceable citations; verifies answer coverage; and
makes failure cases visible instead of hiding them behind a chat interface.

**Live site:** https://evidence-lens-jiachen.slink-drawing-5azwrj.chatgpt.site/
**Evaluation dashboard:** https://evidence-lens-jiachen.slink-drawing-5azwrj.chatgpt.site/evaluation

![EvidenceLens social preview](public/og.png)

## Releases

| Release | Focus | Engineering evidence |
| --- | --- | --- |
| `v0.1.0` | Deterministic browser RAG | Chunking, BM25, citations, refusal, Recall@K/MRR |
| `v0.2.0` | Python service and persistence | FastAPI, Pydantic, SQLite, parsers, API tests |
| `v0.3.0` | Hybrid RAG and verification | Provider interface, vector/hybrid ranking, cited LLM generation |
| `v0.4.0` | Evaluation and delivery | Local BGE, 44-case benchmark, observability, Docker, CI, public failure dashboard |
| `v0.5` (development) | Benchmark integrity | External holdout contract, separated labels, provenance checks |

## v0.5 development boundary

The first v0.5 change does not tune retrieval. It makes external evaluation
possible without pretending that an AI-authored or project-authored set is
independent. Development datasets keep labels inline. An external holdout must:

- declare independent authorship, source, and license;
- keep expected documents and answerability labels in a separate untracked file;
- match every public question ID exactly; and
- record hashes for both the public dataset and private labels in the report.

No external score is claimed until an independently authored set actually
exists. See [`docs/v0.5-pr-review-lab.md`](docs/v0.5-pr-review-lab.md) for the
review, testing, and interview-explanation exercise.

## v0.4 result

The committed report was generated from 11 original learning cards and 44
questions: direct, paraphrased, cross-document, adversarial, and unanswerable.

| Configuration | Recall@3 | MRR@5 | Refusal accuracy | Failures |
| --- | ---: | ---: | ---: | ---: |
| BM25 lexical | `0.851` | `0.802` | `1.000` | `8` |
| Hashing vector | `0.622` | `0.650` | `0.714` | `19` |
| BM25 + hashing | `0.851` | `0.815` | `0.857` | `9` |
| BGE semantic vector | `0.797` | `0.839` | `1.000` | `9` |
| BM25 + BGE | `0.865` | `0.847` | `1.000` | `7` |

These values describe a small development dataset, not production quality.
The report deliberately publishes the remaining failures. Hashing vectors are
a reproducible lexical baseline and are not presented as semantic embeddings.
Latency is machine-dependent; see [`reports/v0.4/evaluation.md`](reports/v0.4/evaluation.md)
for the recorded environment and case details.

## Architecture

```mermaid
flowchart LR
  UI[Next / Vinext UI] -->|public mode| Browser[Browser-local RAG]
  UI -->|localhost only| API[FastAPI API]
  API --> Parse[TXT / MD / PDF parser]
  Parse --> DB[(SQLite documents + chunks)]
  API --> Retrieve{Retrieval strategy}
  DB --> Retrieve
  Retrieve --> BM25[BM25]
  Retrieve --> Hash[Hashing baseline]
  Retrieve --> BGE[FastEmbed BGE]
  Retrieve --> OpenAI[OpenAI-compatible embeddings]
  Retrieve --> Answer[Extractive or cited LLM answer]
  Answer --> Verify[Citation and coverage verifier]
  Verify --> UI
  Eval[44-case evaluator] --> Retrieve
  Eval --> Report[JSON + Markdown report]
  Report --> Dashboard[Public evaluation dashboard]
```

The hosted site never contains a model key. It runs the deterministic browser
demo and displays a pre-generated evaluation snapshot. The Python API and
optional DeepSeek generation remain local.

## Run locally

Frontend:

```bash
pnpm install --frozen-lockfile
pnpm dev
```

Python API with the lightweight baseline:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

Enable local Chinese semantic retrieval:

```powershell
backend/.venv/Scripts/python -m pip install -r backend/requirements-semantic.txt
$env:EVIDENCE_LENS_EMBEDDING_PROVIDER="fastembed"
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

The first semantic query downloads `BAAI/bge-small-zh-v1.5` to the configured
model cache. `/health` reports the selected model and whether it has loaded.

## Docker

The default container starts without downloading a model:

```bash
docker compose up --build
```

For BGE on PowerShell:

```powershell
$env:EVIDENCE_LENS_EMBEDDING_PROVIDER="fastembed"
docker compose up --build
```

SQLite data and model weights use named volumes. The API runs as a non-root
user and exposes a container health check.

## Evaluate

```powershell
Set-Location backend
.venv/Scripts/python -m scripts.evaluate --suite baseline
.venv/Scripts/python -m scripts.evaluate --suite all --cache-dir .model-cache
```

For an independently authored holdout whose labels live under ignored `work/`:

```powershell
.venv/Scripts/python -m scripts.evaluate `
  --suite baseline `
  --dataset ../examples/external-holdout.json `
  --labels ../work/external-holdout.labels.json `
  --output ../work/external-report.json
```

Suites:

- `baseline`: BM25, hashing vector, and hashing hybrid; deterministic CI gate.
- `semantic`: BGE vector and BGE hybrid.
- `all`: all five configurations and the public report snapshot.

The evaluator records Recall@1/3/5, MRR@5, nDCG@5, refusal accuracy, citation
coverage, P50/P95 latency, category breakdowns, and every failed case. CI rejects
deterministic Recall@3 or MRR regressions larger than `0.02`.

## API and observability

- `GET /health`: version, document counts, provider, model, and lazy-load state.
- `GET /v1/metrics`: process-lifetime request, query, error, fallback, and latency summaries.
- `POST /v1/documents/text`: persist pasted text and traceable chunks.
- `POST /v1/documents/upload`: parse TXT, Markdown, and text-based PDF files.
- `POST /v1/query`: lexical/vector/hybrid retrieval and extractive/LLM answers.

Every response includes `X-Request-ID`. Query metrics expose retrieval,
generation, and verification timings plus fallback reasons. Structured logs do
not contain question text, document text, credentials, or model responses.

## Dataset and copyright boundary

The 11 technical cards are original summaries organized around the topic names
of an Alibaba Cloud ACA learning course. No course PDF, slide image, or copied
passage is committed. The dataset stores its provenance statement, category
distribution, version, and SHA-256 hash.

## Known limitations

- The benchmark is deliberately small and written by the project author.
- Refusal thresholds were developed on this dataset and require external validation.
- Hybrid ranking uses fixed weighted fusion rather than learned reranking.
- BGE is Chinese-first; multilingual performance is not established here.
- The verifier uses citation validity and lexical support heuristics, not entailment.
- PDF support extracts embedded text only; scanned pages require OCR.
- SQLite is local and single-instance, with no authentication or tenant isolation.
- Process metrics reset when the API restarts.

See [`docs/engineering-retrospective-v0.4.md`](docs/engineering-retrospective-v0.4.md)
for the decisions, failures, and next version boundary.
