# v0.4 engineering retrospective

## What changed

v0.3 proved that lexical, vector, hybrid, generated answers, and citation
verification could share one pipeline. It did not prove that the vector path
was semantic, that results survived harder questions, or that another engineer
could reproduce the service.

v0.4 adds a quantized local Chinese embedding model, a versioned 44-case
benchmark, public failure exploration, request instrumentation, Docker, and CI.

## Decisions and trade-offs

- **FastEmbed instead of a hosted embedding API:** reproducible and inexpensive,
  but the first run downloads weights and CPU latency varies by machine.
- **BGE small instead of a larger multilingual model:** appropriate for this
  Chinese-first dataset and laptop hardware, but not evidence of English quality.
- **Fixed fusion instead of a reranker:** keeps score components explainable;
  the remaining cross-document failures show where this becomes limiting.
- **Pre-generated public report instead of hosted inference:** protects keys and
  cost, but visitors cannot rerun BGE in the hosted site.
- **Process metrics instead of Prometheus:** enough to expose behavior in a local
  portfolio service without claiming production operations.

## What failed

The deterministic hashing vector ranks exact surface features and performs
worse on semantic rewrites. BGE improves first-relevant rank but does not solve
every cross-document query. Hybrid retrieval gives the best Recall@3 in this
dataset, yet several multi-document questions still return only one expected
source in the top three.

Initial refusal thresholds accepted unrelated questions because BM25 scores are
not comparable across queries and BGE similarities have a different scale from
hash vectors. v0.4 therefore exposes provider-aware thresholds and records all
failed cases. These thresholds remain development heuristics, not calibrated
probabilities.

## What I can explain in an interview

- Why query and passage embeddings must be separate provider operations.
- Why Recall@K and MRR measure different retrieval behavior.
- Why a good aggregate score can hide category-specific failures.
- How provider fallbacks remain visible to the caller.
- Why public frontend code must never contain a model key.
- What Docker, health checks, request IDs, structured logs, and CI add to a
  student project.

## Next boundary

The next version should use an external, independently authored evaluation set
before tuning more thresholds. A reranker or learned fusion is worth testing
only after that dataset exists. Multi-Agent orchestration is intentionally out
of scope until retrieval and verification evidence is stronger.
