from __future__ import annotations

from dataclasses import dataclass

from .providers import EmbeddingProvider
from .retrieval import RetrievalMode, StoredChunk, retrieve_with_strategy


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    expected_document_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationDetail:
    id: str
    retrieved_document_ids: tuple[str, ...]
    recall: float
    reciprocal_rank: float


@dataclass(frozen=True)
class EvaluationReport:
    retrieval_mode: str
    embedding_provider: str | None
    cases: int
    recall_at_k: float
    mean_reciprocal_rank: float
    details: tuple[EvaluationDetail, ...]


def evaluate_retrieval(
    chunks: list[StoredChunk],
    cases: list[EvaluationCase],
    k: int = 3,
    *,
    retrieval_mode: RetrievalMode = "lexical",
    embedding_provider: EmbeddingProvider | None = None,
) -> EvaluationReport:
    details: list[EvaluationDetail] = []

    for case in cases:
        retrieved_document_ids = tuple(
            item.chunk.document_id
            for item in retrieve_with_strategy(
                chunks,
                case.question,
                k,
                mode=retrieval_mode,
                embedding_provider=embedding_provider,
            )
        )
        unique_retrieved = set(retrieved_document_ids)
        relevant_retrieved = [
            document_id
            for document_id in case.expected_document_ids
            if document_id in unique_retrieved
        ]
        recall = (
            len(relevant_retrieved) / len(case.expected_document_ids)
            if case.expected_document_ids
            else 1.0
        )
        first_relevant_rank = next(
            (
                index
                for index, document_id in enumerate(retrieved_document_ids)
                if document_id in case.expected_document_ids
            ),
            None,
        )
        reciprocal_rank = (
            0.0 if first_relevant_rank is None else 1 / (first_relevant_rank + 1)
        )
        details.append(
            EvaluationDetail(
                id=case.id,
                retrieved_document_ids=retrieved_document_ids,
                recall=recall,
                reciprocal_rank=reciprocal_rank,
            )
        )

    divisor = max(len(cases), 1)
    return EvaluationReport(
        retrieval_mode=retrieval_mode,
        embedding_provider=(
            embedding_provider.name if embedding_provider is not None else None
        ),
        cases=len(cases),
        recall_at_k=sum(detail.recall for detail in details) / divisor,
        mean_reciprocal_rank=(
            sum(detail.reciprocal_rank for detail in details) / divisor
        ),
        details=tuple(details),
    )
