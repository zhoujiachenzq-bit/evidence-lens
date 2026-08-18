from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.evaluation import EvaluationCase, EvaluationReport, evaluate_retrieval
from app.evaluation_dataset import load_dataset
from app.providers import (
    CachedEmbeddingProvider,
    FastEmbedEmbeddingProvider,
    HashingEmbeddingProvider,
)
from app.retrieval import StoredChunk


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
DEFAULT_DATASET = PROJECT_ROOT / "examples" / "evaluation-v0.4.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "work" / "evaluation-v0.5-dev.json"
EVALUATOR_RELEASE = "0.5.0-dev.1"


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
    dataset_policy = report["dataset"]["evaluationPolicy"]
    lines = [
        f"# EvidenceLens {report['release']} Evaluation Report",
        "",
        f"Generated: `{report['generatedAt']}`",
        "",
        f"Dataset: `{report['dataset']['version']}` / `{report['dataset']['sha256'][:12]}`",
        "",
        f"Policy: `{dataset_policy['kind']}` / labels `{dataset_policy['labelMode']}`",
        "",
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
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Separate private labels file required by external-holdout datasets.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
    )
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    metadata, chunks, cases = load_dataset(args.dataset, args.labels)
    runs = run_suite(
        args.suite,
        chunks,
        cases,
        model_name=args.model,
        cache_dir=args.cache_dir,
    )
    report = {
        "schemaVersion": 2,
        "release": EVALUATOR_RELEASE,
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

    print(f"EvidenceLens {EVALUATOR_RELEASE} evaluation")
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
