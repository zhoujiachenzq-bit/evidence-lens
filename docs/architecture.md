# EvidenceLens v0.4 architecture

## Data flow

1. The user selects or pastes documents in the frontend.
2. Public deployments build a temporary browser index. Local deployments can
   write the selected documents to FastAPI and SQLite.
3. The query selects BM25, vector, or fixed-weight hybrid retrieval.
4. Vector retrieval calls `embed_query` separately from `embed_documents`.
5. FastEmbed is lazy: process startup does not download or initialize BGE.
6. The answer layer either extracts evidence sentences or calls a configured
   OpenAI-compatible chat model with numbered evidence.
7. The verifier checks citation indices, factual-sentence coverage, and lexical
   support. Provider failures return a visible fallback reason.

## Trust boundaries

- Browser mode holds pasted text in memory only.
- SQLite stores extracted text and metadata, never original upload bytes.
- Model credentials exist only in local environment variables.
- Logs include request and performance metadata, never user text or secrets.
- The hosted evaluation page reads a committed report, not a live model API.

## Failure paths

| Failure | Behavior | Visible evidence |
| --- | --- | --- |
| Embedding package/model unavailable | lexical retrieval fallback | `embedding_provider_error` |
| Chat provider unavailable | extractive answer fallback | `answer_provider_error` |
| Low retrieval evidence | explicit refusal | verification checks and confidence |
| Invalid or unsupported upload | HTTP 422 | stable error detail |
| API unreachable from frontend | browser-local fallback | execution label and notice |

## Operational model

The metrics registry is intentionally process-local. It keeps only bounded
latency samples and aggregate counts. This is enough to demonstrate request
instrumentation without introducing a cloud dependency or pretending to be a
production monitoring system.
