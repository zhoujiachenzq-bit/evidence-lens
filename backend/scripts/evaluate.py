from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.evaluation import EvaluationCase, EvaluationReport, evaluate_retrieval
from app.providers import (
    CachedEmbeddingProvider,
    FastEmbedEmbeddingProvider,
    HashingEmbeddingProvider,
)
from app.retrieval import StoredChunk, chunk_text


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
DEFAULT_DATASET = PROJECT_ROOT / "examples" / "evaluation-v0.4.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "v0.4" / "evaluation.json"


def load_dataset(path: Path) -> tuple[dict[str, Any], list[StoredChunk], list[EvaluationCase]]:
    raw = path.read_bytes()
    dataset = json.loads(raw.decode("utf-8"))
    documents = dataset.get("documents", [])
    cases_payload = dataset.get("cases", [])
    document_ids = [document["id"] for document in documents]
    case_ids = [case["id"] for case in cases_payload]

    if len(documents) != 11 or len(cases_payload) != 44:
        raise ValueError("v0.4 dataset must contain exactly 11 documents and 44 cases.")
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Dataset document IDs must be unique.")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Dataset case IDs must be unique.")

    categories = {case["category"] for case in cases_payload}
    expected_categories = {
        "direct",
        "paraphrase",
        "cross",
        "adversarial",
        "unanswerable",
    }
    if categories != expected_categories:
        raise ValueError("Dataset categories are incomplete.")

    known_documents = set(document_ids)
    for case in cases_payload:
        expected = set(case["expectedDocumentIds"])
        if not expected.issubset(known_documents):
            raise ValueError(f"Case {case['id']} references an unknown document.")
        if bool(expected) != bool(case["shouldAnswer"]):
            raise ValueError(f"Case {case['id']} has an invalid answerability label.")

    chunks = [
        StoredChunk(
            id=f"{document['id']}:{index}",
            document_id=document["id"],
            title=document["title"],
            text=text,
        )
        for document in documents
        for index, text in enumerate(chunk_text(document["text"]))
    ]
    cases = [
        EvaluationCase(
            id=case["id"],
            question=case["question"],
            expected_document_ids=tuple(case["expectedDocumentIds"]),
            category=case["category"],
            should_answer=case["shouldAnswer"],
        )
        for case in cases_payload
    ]
    metadata = {
        "version": dataset["version"],
        "title": dataset["title"],
        "documents": len(documents),
        "chunks": len(chunks),
        "cases": len(cases),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "categories": {
            category: sum(1 for case in cases if case.category == category)
            for category in sorted(categories)
        },
        "provenance": dataset["provenance"],
    }
    return metadata, chunks, cases


def serialize_run(identifier: str, label: str, report: EvaluationReport) -> dict[str, Any]:
    payload = asdict(report)
    payload.update({"id": identifier, "label": label})
    return payload


def run_suite(
    suite: str,
    chunks: list[StoredChunk],
    cases: list[EvaluationCase],
    *,
    model_name: str,
    cache_dir: str | None,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if suite in {"baseline", "all"}:
        hashing = CachedEmbeddingProvider(HashingEmbeddingProvider())
        runs.extend(
            [
                serialize_run(
                    "bm25-lexical",
                    "BM25 关键词",
                    evaluate_retrieval(chunks, cases, retrieval_mode="lexical"),
                ),
                serialize_run(
                    "hashing-vector",
                    "哈希向量",
                    evaluate_retrieval(
                        chunks,
                        cases,
                        retrieval_mode="vector",
                        embedding_provider=hashing,
                    ),
                ),
                serialize_run(
                    "hashing-hybrid",
                    "BM25 + 哈希向量",
                    evaluate_retrieval(
                        chunks,
                        cases,
                        retrieval_mode="hybrid",
                        embedding_provider=hashing,
                    ),
                ),
            ]
        )

    if suite in {"semantic", "all"}:
        semantic = CachedEmbeddingProvider(
            FastEmbedEmbeddingProvider(model_name, cache_dir)
        )
        runs.extend(
            [
                serialize_run(
                    "bge-vector",
                    "BGE 语义向量",
                    evaluate_retrieval(
                        chunks,
                        cases,
                        retrieval_mode="vector",
                        embedding_provider=semantic,
                    ),
                ),
                serialize_run(
                    "bge-hybrid",
                    "BM25 + BGE",
                    evaluate_retrieval(
                        chunks,
                        cases,
                        retrieval_mode="hybrid",
                        embedding_provider=semantic,
                    ),
                ),
            ]
        )
    return runs


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# EvidenceLens v0.4 Evaluation Report",
        "",
        f"Generated: `{report['generatedAt']}`  ",
        f"Dataset: `{report['dataset']['version']}` / `{report['dataset']['sha256'][:12]}`  ",
        f"Cases: `{report['dataset']['cases']}` across `{report['dataset']['documents']}` documents",
        "",
        "## Retrieval comparison",
        "",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Refusal | P50 ms | P95 ms | Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        lines.append(
            "| {label} | {recall_at_1:.3f} | {recall_at_3:.3f} | "
            "{recall_at_5:.3f} | {mean_reciprocal_rank:.3f} | "
            "{ndcg_at_5:.3f} | {refusal_accuracy:.3f} | "
            "{latency_p50_ms:.2f} | {latency_p95_ms:.2f} | {failures} |".format(
                **run
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Scores describe this small, versioned development dataset; they are not a production-quality claim.",
            "- Hashing vectors are a deterministic lexical baseline, not a semantic model.",
            "- BGE runs use local CPU inference and may show different latency across machines.",
            "- Unanswerable cases measure the current score-threshold refusal behavior.",
            "",
            "## Failed cases",
            "",
        ]
    )
    for run in report["runs"]:
        failures = [
            detail
            for detail in run["details"]
            if (
                detail["should_answer"]
                and (detail["recall_at_3"] < 1 or detail["refused"])
            )
            or (not detail["should_answer"] and not detail["refused"])
        ]
        lines.append(f"### {run['label']} ({len(failures)})")
        lines.append("")
        if not failures:
            lines.append("No failures under the current rule.")
        for detail in failures:
            expected = ", ".join(detail["expected_document_ids"]) or "REFUSE"
            retrieved = ", ".join(detail["retrieved_document_ids"]) or "NONE"
            lines.append(
                f"- `{detail['id']}` ({detail['category']}): expected `{expected}`, retrieved `{retrieved}`, refused `{detail['refused']}`."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EvidenceLens retrieval.")
    parser.add_argument(
        "--suite",
        choices=("baseline", "semantic", "all"),
        default="baseline",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
    )
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    metadata, chunks, cases = load_dataset(args.dataset)
    runs = run_suite(
        args.suite,
        chunks,
        cases,
        model_name=args.model,
        cache_dir=args.cache_dir,
    )
    report = {
        "schemaVersion": 1,
        "release": "0.4.0",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "implementation": platform.python_implementation(),
        },
        "dataset": metadata,
        "runs": runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")

    print("EvidenceLens v0.4 evaluation")
    print(f"dataset={metadata['sha256'][:12]} suite={args.suite} cases={len(cases)}")
    for run in runs:
        print(
            f"{run['id']}: R@3={run['recall_at_3']:.3f} "
            f"MRR={run['mean_reciprocal_rank']:.3f} "
            f"refusal={run['refusal_accuracy']:.3f} "
            f"p95={run['latency_p95_ms']:.2f}ms failures={run['failures']}"
        )
    print(f"json={args.output}")
    print(f"markdown={markdown_path}")


if __name__ == "__main__":
    main()
