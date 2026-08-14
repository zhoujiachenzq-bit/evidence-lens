# EvidenceLens v0.4 Evaluation Report

Generated: `2026-08-14T12:32:40.024492+00:00`

Dataset: `0.4.0` / `e5325b3edf18`
Cases: `44` across `11` documents

## Retrieval comparison

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Refusal | P50 ms | P95 ms | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 关键词 | 0.595 | 0.851 | 0.878 | 0.802 | 1.211 | 1.000 | 2.05 | 2.53 | 8 |
| 哈希向量 | 0.446 | 0.622 | 0.757 | 0.650 | 0.882 | 0.714 | 3.38 | 3.95 | 19 |
| BM25 + 哈希向量 | 0.622 | 0.851 | 0.878 | 0.815 | 1.215 | 0.857 | 3.35 | 3.85 | 9 |
| BGE 语义向量 | 0.649 | 0.797 | 0.932 | 0.839 | 1.259 | 1.000 | 7.59 | 8.78 | 9 |
| BM25 + BGE | 0.676 | 0.865 | 0.878 | 0.847 | 1.286 | 1.000 | 5.14 | 5.64 | 7 |

## Interpretation

- Scores describe this small, versioned development dataset; they are not a production-quality claim.
- Hashing vectors are a deterministic lexical baseline, not a semantic model.
- BGE runs use local CPU inference and may show different latency across machines.
- Unanswerable cases measure the current score-threshold refusal behavior.

## Failed cases

### BM25 关键词 (8)

- `p04` (paraphrase): expected `lesson-04-rag`, retrieved `lesson-09-self-check, lesson-02-applications, lesson-07-knowledge-tools, lesson-01-foundations, lesson-01-foundations`, refused `False`.
- `p09` (paraphrase): expected `lesson-09-self-check`, retrieved `lesson-10-safety, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-02-applications, lesson-02-applications`, refused `False`.
- `c01` (cross): expected `lesson-03-prompting, lesson-04-rag`, retrieved `lesson-01-foundations, lesson-05-finetuning, lesson-03-prompting, lesson-03-prompting, lesson-10-safety`, refused `False`.
- `c02` (cross): expected `lesson-04-rag, lesson-05-finetuning`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-01-foundations, lesson-03-prompting, lesson-02-applications`, refused `False`.
- `c04` (cross): expected `lesson-07-knowledge-tools, lesson-10-safety`, retrieved `lesson-01-foundations, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-03-prompting, lesson-07-knowledge-tools`, refused `False`.
- `c06` (cross): expected `lesson-04-rag, lesson-10-safety`, retrieved `lesson-02-applications, lesson-02-applications, lesson-09-self-check, lesson-01-foundations, lesson-07-knowledge-tools`, refused `False`.
- `c08` (cross): expected `lesson-09-self-check, lesson-11-summary`, retrieved `lesson-11-summary, lesson-11-summary, lesson-11-summary, lesson-09-self-check, lesson-05-finetuning`, refused `False`.
- `a04` (adversarial): expected `lesson-06-desktop-agent, lesson-10-safety`, retrieved `lesson-06-desktop-agent, lesson-06-desktop-agent, lesson-07-knowledge-tools, lesson-10-safety, lesson-10-safety`, refused `False`.

### 哈希向量 (19)

- `d03` (direct): expected `lesson-03-prompting`, retrieved `lesson-01-foundations, lesson-02-applications, lesson-05-finetuning, lesson-03-prompting, lesson-05-finetuning`, refused `False`.
- `d04` (direct): expected `lesson-04-rag`, retrieved `lesson-09-self-check, lesson-03-prompting, lesson-09-self-check, lesson-10-safety, lesson-11-summary`, refused `False`.
- `d05` (direct): expected `lesson-05-finetuning`, retrieved `lesson-04-rag, lesson-07-knowledge-tools, lesson-10-safety, lesson-07-knowledge-tools, lesson-11-summary`, refused `False`.
- `d09` (direct): expected `lesson-09-self-check`, retrieved `lesson-01-foundations, lesson-10-safety, lesson-10-safety, lesson-11-summary, lesson-06-desktop-agent`, refused `False`.
- `p02` (paraphrase): expected `lesson-02-applications`, retrieved `lesson-11-summary, lesson-07-knowledge-tools, lesson-09-self-check, lesson-03-prompting, lesson-03-prompting`, refused `True`.
- `p03` (paraphrase): expected `lesson-03-prompting`, retrieved `lesson-10-safety, lesson-11-summary, lesson-05-finetuning, lesson-03-prompting, lesson-01-foundations`, refused `False`.
- `p04` (paraphrase): expected `lesson-04-rag`, retrieved `lesson-09-self-check, lesson-07-knowledge-tools, lesson-01-foundations, lesson-05-finetuning, lesson-10-safety`, refused `False`.
- `p05` (paraphrase): expected `lesson-05-finetuning`, retrieved `lesson-01-foundations, lesson-01-foundations, lesson-02-applications, lesson-09-self-check, lesson-11-summary`, refused `False`.
- `p06` (paraphrase): expected `lesson-06-desktop-agent`, retrieved `lesson-03-prompting, lesson-05-finetuning, lesson-09-self-check, lesson-01-foundations, lesson-06-desktop-agent`, refused `True`.
- `c01` (cross): expected `lesson-03-prompting, lesson-04-rag`, retrieved `lesson-01-foundations, lesson-05-finetuning, lesson-04-rag, lesson-07-knowledge-tools, lesson-01-foundations`, refused `False`.
- `c02` (cross): expected `lesson-04-rag, lesson-05-finetuning`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-01-foundations, lesson-03-prompting, lesson-09-self-check`, refused `False`.
- `c04` (cross): expected `lesson-07-knowledge-tools, lesson-10-safety`, retrieved `lesson-07-knowledge-tools, lesson-01-foundations, lesson-07-knowledge-tools, lesson-05-finetuning, lesson-11-summary`, refused `False`.
- `c06` (cross): expected `lesson-04-rag, lesson-10-safety`, retrieved `lesson-02-applications, lesson-05-finetuning, lesson-03-prompting, lesson-08-skills, lesson-06-desktop-agent`, refused `False`.
- `c07` (cross): expected `lesson-01-foundations, lesson-02-applications`, retrieved `lesson-02-applications, lesson-07-knowledge-tools, lesson-05-finetuning, lesson-04-rag, lesson-10-safety`, refused `False`.
- `c08` (cross): expected `lesson-09-self-check, lesson-11-summary`, retrieved `lesson-09-self-check, lesson-09-self-check, lesson-03-prompting, lesson-11-summary, lesson-11-summary`, refused `False`.
- `a06` (adversarial): expected `lesson-04-rag, lesson-09-self-check`, retrieved `lesson-04-rag, lesson-02-applications, lesson-01-foundations, lesson-09-self-check, lesson-08-skills`, refused `False`.
- `a07` (adversarial): expected `lesson-11-summary`, retrieved `lesson-09-self-check, lesson-10-safety, lesson-09-self-check, lesson-05-finetuning, lesson-11-summary`, refused `False`.
- `u02` (unanswerable): expected `REFUSE`, retrieved `lesson-06-desktop-agent, lesson-08-skills, lesson-07-knowledge-tools, lesson-11-summary, lesson-06-desktop-agent`, refused `False`.
- `u05` (unanswerable): expected `REFUSE`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-01-foundations, lesson-11-summary, lesson-06-desktop-agent`, refused `False`.

### BM25 + 哈希向量 (9)

- `p04` (paraphrase): expected `lesson-04-rag`, retrieved `lesson-09-self-check, lesson-07-knowledge-tools, lesson-02-applications, lesson-01-foundations, lesson-05-finetuning`, refused `False`.
- `p09` (paraphrase): expected `lesson-09-self-check`, retrieved `lesson-10-safety, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-02-applications, lesson-02-applications`, refused `False`.
- `c01` (cross): expected `lesson-03-prompting, lesson-04-rag`, retrieved `lesson-01-foundations, lesson-05-finetuning, lesson-03-prompting, lesson-03-prompting, lesson-10-safety`, refused `False`.
- `c02` (cross): expected `lesson-04-rag, lesson-05-finetuning`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-01-foundations, lesson-03-prompting, lesson-02-applications`, refused `False`.
- `c04` (cross): expected `lesson-07-knowledge-tools, lesson-10-safety`, retrieved `lesson-01-foundations, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-03-prompting`, refused `False`.
- `c06` (cross): expected `lesson-04-rag, lesson-10-safety`, retrieved `lesson-02-applications, lesson-09-self-check, lesson-02-applications, lesson-01-foundations, lesson-08-skills`, refused `False`.
- `c08` (cross): expected `lesson-09-self-check, lesson-11-summary`, retrieved `lesson-11-summary, lesson-11-summary, lesson-11-summary, lesson-09-self-check, lesson-08-skills`, refused `False`.
- `a04` (adversarial): expected `lesson-06-desktop-agent, lesson-10-safety`, retrieved `lesson-06-desktop-agent, lesson-06-desktop-agent, lesson-07-knowledge-tools, lesson-10-safety, lesson-10-safety`, refused `False`.
- `u05` (unanswerable): expected `REFUSE`, retrieved `lesson-05-finetuning, lesson-04-rag, lesson-01-foundations, lesson-09-self-check, lesson-10-safety`, refused `False`.

### BGE 语义向量 (9)

- `d04` (direct): expected `lesson-04-rag`, retrieved `lesson-08-skills, lesson-08-skills, lesson-08-skills, lesson-04-rag, lesson-05-finetuning`, refused `False`.
- `p04` (paraphrase): expected `lesson-04-rag`, retrieved `lesson-02-applications, lesson-10-safety, lesson-02-applications, lesson-04-rag, lesson-09-self-check`, refused `False`.
- `p05` (paraphrase): expected `lesson-05-finetuning`, retrieved `lesson-02-applications, lesson-01-foundations, lesson-10-safety, lesson-05-finetuning, lesson-01-foundations`, refused `False`.
- `p08` (paraphrase): expected `lesson-08-skills`, retrieved `lesson-11-summary, lesson-06-desktop-agent, lesson-05-finetuning, lesson-02-applications, lesson-08-skills`, refused `False`.
- `c01` (cross): expected `lesson-03-prompting, lesson-04-rag`, retrieved `lesson-01-foundations, lesson-02-applications, lesson-05-finetuning, lesson-03-prompting, lesson-10-safety`, refused `False`.
- `c02` (cross): expected `lesson-04-rag, lesson-05-finetuning`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-03-prompting, lesson-05-finetuning, lesson-08-skills`, refused `False`.
- `c04` (cross): expected `lesson-07-knowledge-tools, lesson-10-safety`, retrieved `lesson-07-knowledge-tools, lesson-04-rag, lesson-07-knowledge-tools, lesson-08-skills, lesson-07-knowledge-tools`, refused `False`.
- `a06` (adversarial): expected `lesson-04-rag, lesson-09-self-check`, retrieved `lesson-04-rag, lesson-08-skills, lesson-10-safety, lesson-11-summary, lesson-09-self-check`, refused `False`.
- `a07` (adversarial): expected `lesson-11-summary`, retrieved `lesson-06-desktop-agent, lesson-09-self-check, lesson-03-prompting, lesson-04-rag, lesson-01-foundations`, refused `False`.

### BM25 + BGE (7)

- `p04` (paraphrase): expected `lesson-04-rag`, retrieved `lesson-09-self-check, lesson-02-applications, lesson-07-knowledge-tools, lesson-01-foundations, lesson-01-foundations`, refused `False`.
- `p09` (paraphrase): expected `lesson-09-self-check`, retrieved `lesson-10-safety, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-02-applications, lesson-02-applications`, refused `False`.
- `c01` (cross): expected `lesson-03-prompting, lesson-04-rag`, retrieved `lesson-01-foundations, lesson-05-finetuning, lesson-03-prompting, lesson-03-prompting, lesson-03-prompting`, refused `False`.
- `c02` (cross): expected `lesson-04-rag, lesson-05-finetuning`, retrieved `lesson-05-finetuning, lesson-05-finetuning, lesson-03-prompting, lesson-01-foundations, lesson-02-applications`, refused `False`.
- `c04` (cross): expected `lesson-07-knowledge-tools, lesson-10-safety`, retrieved `lesson-01-foundations, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-07-knowledge-tools, lesson-04-rag`, refused `False`.
- `c06` (cross): expected `lesson-04-rag, lesson-10-safety`, retrieved `lesson-02-applications, lesson-09-self-check, lesson-02-applications, lesson-07-knowledge-tools, lesson-01-foundations`, refused `False`.
- `c08` (cross): expected `lesson-09-self-check, lesson-11-summary`, retrieved `lesson-11-summary, lesson-11-summary, lesson-11-summary, lesson-09-self-check, lesson-05-finetuning`, refused `False`.
