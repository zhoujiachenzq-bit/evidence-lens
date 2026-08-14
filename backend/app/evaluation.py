from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from .providers import EmbeddingProvider
from .retrieval import RetrievalMode, StoredChunk, answer_question


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    expected_document_ids: tuple[str, ...]
    category: str = "direct"
    should_answer: bool = True


@dataclass(frozen=True)
class EvaluationDetail:
    id: str
    category: str
    should_answer: bool
    expected_document_ids: tuple[str, ...]
    retrieved_document_ids: tuple[str, ...]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float
    refused: bool
    citation_coverage: float
    top_score: float
    elapsed_ms: float

    @property
    def recall(self) -> float:
        return self.recall_at_5


@dataclass(frozen=True)
class CategoryReport:
    category: str
    cases: int
    recall_at_3: float | None
    mean_reciprocal_rank: float | None
    refusal_accuracy: float | None


@dataclass(frozen=True)
class EvaluationReport:
    retrieval_mode: str
    embedding_provider: str | None
    cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mean_reciprocal_rank: float
    ndcg_at_5: float
    refusal_accuracy: float
    citation_coverage: float
    latency_p50_ms: float
    latency_p95_ms: float
    failures: int
    categories: tuple[CategoryReport, ...]
    details: tuple[EvaluationDetail, ...]

    @property
    def recall_at_k(self) -> float:
        return self.recall_at_5


def _recall(retrieved: tuple[str, ...], expected: tuple[str, ...], k: int) -> float:
    if not expected:
        return 0.0
    return len(set(retrieved[:k]).intersection(expected)) / len(set(expected))


def _reciprocal_rank(
    retrieved: tuple[str, ...], expected: tuple[str, ...], k: int
) -> float:
    for rank, document_id in enumerate(retrieved[:k], start=1):
        if document_id in expected:
            return 1 / rank
    return 0.0


def _ndcg(retrieved: tuple[str, ...], expected: tuple[str, ...], k: int) -> float:
    if not expected:
        return 0.0
    gains = [1.0 if document_id in expected else 0.0 for document_id in retrieved[:k]]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal_hits = min(len(set(expected)), k)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(math.ceil(percentile * len(ordered)) - 1, 0)
    return ordered[index]


def evaluate_retrieval(
    chunks: list[StoredChunk],
    cases: list[EvaluationCase],
    k: int = 5,
    *,
    retrieval_mode: RetrievalMode = "lexical",
    embedding_provider: EmbeddingProvider | None = None,
) -> EvaluationReport:
    details: list[EvaluationDetail] = []

    for case in cases:
        response = answer_question(
            chunks,
            case.question,
            k,
            retrieval_mode=retrieval_mode,
            embedding_provider=embedding_provider,
        )
        retrieved = tuple(citation.document_id for citation in response.citations)
        refused = "选择拒答" in response.answer or "证据不足" in response.answer
        details.append(
            EvaluationDetail(
                id=case.id,
                category=case.category,
                should_answer=case.should_answer,
                expected_document_ids=case.expected_document_ids,
                retrieved_document_ids=retrieved,
                recall_at_1=_recall(retrieved, case.expected_document_ids, 1),
                recall_at_3=_recall(retrieved, case.expected_document_ids, 3),
                recall_at_5=_recall(retrieved, case.expected_document_ids, 5),
                reciprocal_rank=_reciprocal_rank(
                    retrieved, case.expected_document_ids, 5
                ),
                ndcg_at_5=_ndcg(retrieved, case.expected_document_ids, 5),
                refused=refused,
                citation_coverage=response.metrics.citation_coverage,
                top_score=response.metrics.top_score,
                elapsed_ms=response.metrics.elapsed_ms,
            )
        )

    answerable = [detail for detail in details if detail.should_answer]
    unanswerable = [detail for detail in details if not detail.should_answer]

    def average(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    category_reports: list[CategoryReport] = []
    for category in sorted({detail.category for detail in details}):
        category_details = [detail for detail in details if detail.category == category]
        category_answerable = [detail for detail in category_details if detail.should_answer]
        category_unanswerable = [detail for detail in category_details if not detail.should_answer]
        category_reports.append(
            CategoryReport(
                category=category,
                cases=len(category_details),
                recall_at_3=(
                    average([detail.recall_at_3 for detail in category_answerable])
                    if category_answerable
                    else None
                ),
                mean_reciprocal_rank=(
                    average(
                        [detail.reciprocal_rank for detail in category_answerable]
                    )
                    if category_answerable
                    else None
                ),
                refusal_accuracy=(
                    average([float(detail.refused) for detail in category_unanswerable])
                    if category_unanswerable
                    else None
                ),
            )
        )

    failures = sum(
        1
        for detail in details
        if (
            detail.should_answer
            and (detail.recall_at_3 < 1 or detail.refused)
        )
        or (not detail.should_answer and not detail.refused)
    )
    latencies = [detail.elapsed_ms for detail in details]
    return EvaluationReport(
        retrieval_mode=retrieval_mode,
        embedding_provider=(
            embedding_provider.name if embedding_provider is not None else None
        ),
        cases=len(cases),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        recall_at_1=average([detail.recall_at_1 for detail in answerable]),
        recall_at_3=average([detail.recall_at_3 for detail in answerable]),
        recall_at_5=average([detail.recall_at_5 for detail in answerable]),
        mean_reciprocal_rank=average(
            [detail.reciprocal_rank for detail in answerable]
        ),
        ndcg_at_5=average([detail.ndcg_at_5 for detail in answerable]),
        refusal_accuracy=average([float(detail.refused) for detail in unanswerable]),
        citation_coverage=average(
            [detail.citation_coverage for detail in answerable if not detail.refused]
        ),
        latency_p50_ms=median(latencies) if latencies else 0.0,
        latency_p95_ms=_percentile(latencies, 0.95),
        failures=failures,
        categories=tuple(category_reports),
        details=tuple(details),
    )
