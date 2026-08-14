from __future__ import annotations

import json
from pathlib import Path

from app.evaluation import EvaluationCase, evaluate_retrieval
from app.providers import HashingEmbeddingProvider
from app.retrieval import StoredChunk, chunk_text


BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = BACKEND_ROOT.parent / "examples" / "evaluation-dataset.json"


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    chunks = [
        StoredChunk(
            id=f"{document['id']}:{index}",
            document_id=document["id"],
            title=document["title"],
            text=text,
        )
        for document in dataset["documents"]
        for index, text in enumerate(chunk_text(document["text"]))
    ]
    cases = [
        EvaluationCase(
            id=item["id"],
            question=item["question"],
            expected_document_ids=tuple(item["expectedDocumentIds"]),
        )
        for item in dataset["cases"]
    ]
    print("EvidenceLens Python retrieval evaluation")
    provider = HashingEmbeddingProvider()
    for mode in ("lexical", "vector", "hybrid"):
        report = evaluate_retrieval(
            chunks,
            cases,
            3,
            retrieval_mode=mode,
            embedding_provider=provider,
        )
        print(f"\n[{mode}] provider={report.embedding_provider or 'none'}")
        print(f"Cases: {report.cases}")
        print(f"Recall@3: {report.recall_at_k:.3f}")
        print(f"MRR: {report.mean_reciprocal_rank:.3f}")
        for detail in report.details:
            retrieved = ",".join(detail.retrieved_document_ids)
            print(
                f"- {detail.id}: recall={detail.recall:.2f}, "
                f"rr={detail.reciprocal_rank:.2f}, retrieved={retrieved}"
            )


if __name__ == "__main__":
    main()
