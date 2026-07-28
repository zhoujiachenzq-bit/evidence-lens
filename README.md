# EvidenceLens

EvidenceLens is an evidence-first RAG portfolio project. It retrieves traceable
document chunks, builds an extractive answer with inline citations, and verifies
that every citation points to retrieved evidence.

## Why this project

Current AI application roles repeatedly ask for Python engineering, document
parsing, RAG, retrieval evaluation, APIs, testing, Docker, and deployment.
EvidenceLens is designed as a four-week learning project that makes those skills
observable instead of presenting course knowledge as production experience.

## Current vertical slice

- Local-first Chinese and English tokenization
- Paragraph and sentence-aware chunking
- BM25-style lexical retrieval
- Extractive grounded answers with `【n】` citations
- Explicit refusal when evidence is weak
- Citation and evidence verification checks
- Retrieval evaluation with Recall@K and MRR
- Interactive browser demo with paste-your-own-text support
- Unit tests for tokenization, chunking, ranking, citations, and refusal

No document is uploaded in v0.1. The browser demo runs locally and keeps pasted
text in memory only.

## Baseline result

The current five-case synthetic evaluation set scores:

- Recall@3: `1.000`
- MRR: `0.900`
- Core tests: `6/6` passing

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

## Four-week roadmap

### Week 1: reliable retrieval core

- Finish the deterministic vertical slice
- Add an evaluation dataset with Recall@K and MRR
- Record baseline retrieval quality and failure cases

### Week 2: Python service

- Add a FastAPI backend with Pydantic contracts
- Parse PDF, Markdown, and text
- Store document and chunk metadata in SQLite
- Add API and integration tests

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

- V0.1 uses lexical retrieval rather than semantic embeddings.
- Chinese tokenization uses characters and bigrams, not a production segmenter.
- The answer builder is extractive and deterministic; it is not yet connected to
  an LLM.
- There is no persistence, authentication, PDF parser, or multi-user isolation.
- Confidence is a transparent retrieval heuristic, not a calibrated probability.

These limitations are intentional and documented. Each roadmap step should add a
measurable capability rather than hide missing engineering behind a chat UI.
