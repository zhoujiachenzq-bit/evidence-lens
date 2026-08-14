from app.evaluation import EvaluationCase, evaluate_retrieval
from app.providers import HashingEmbeddingProvider
from app.retrieval import StoredChunk


def test_evaluate_retrieval_calculates_recall_and_mrr() -> None:
    chunks = [
        StoredChunk("rag:0", "rag", "RAG", "RAG 系统保存证据并验证引用。"),
        StoredChunk("api:0", "api", "API", "FastAPI 使用 Pydantic 校验请求。"),
    ]
    cases = [
        EvaluationCase("rag", "如何验证 RAG 引用？", ("rag",)),
        EvaluationCase("api", "FastAPI 如何校验请求？", ("api",)),
    ]

    report = evaluate_retrieval(chunks, cases, 2)

    assert report.cases == 2
    assert report.recall_at_k == 1
    assert report.mean_reciprocal_rank == 1

    hybrid = evaluate_retrieval(
        chunks,
        cases,
        2,
        retrieval_mode="hybrid",
        embedding_provider=HashingEmbeddingProvider(),
    )
    assert hybrid.retrieval_mode == "hybrid"
    assert hybrid.embedding_provider == "hashing-vector-v1"
    assert hybrid.recall_at_k == 1


def test_evaluation_tracks_refusal_and_extended_metrics() -> None:
    chunks = [
        StoredChunk("rag:0", "rag", "RAG", "RAG 答案需要引用证据片段。"),
    ]
    cases = [
        EvaluationCase("answer", "RAG 答案需要什么？", ("rag",)),
        EvaluationCase(
            "refuse",
            "长沙明天会下雨吗？",
            (),
            category="unanswerable",
            should_answer=False,
        ),
    ]

    report = evaluate_retrieval(chunks, cases, 5)

    assert report.answerable_cases == 1
    assert report.unanswerable_cases == 1
    assert report.recall_at_3 == 1
    assert report.refusal_accuracy == 1
    assert report.ndcg_at_5 == 1
