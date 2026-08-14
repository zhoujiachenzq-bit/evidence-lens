from app.models import CitationResponse
from app.retrieval import (
    StoredChunk,
    answer_question,
    chunk_text,
    retrieve,
    retrieve_with_strategy,
    tokenize,
    verify_answer,
)


class StubEmbeddingProvider:
    name = "stub-semantic"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if "framework" in text or "FastAPI" in text else [0.0, 1.0]
            for text in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "framework" in text else [0.0, 1.0]


def test_tokenize_supports_english_and_chinese_bigrams() -> None:
    tokens = tokenize("FastAPI 支持中文检索")

    assert "fastapi" in tokens
    assert "中文" in tokens
    assert "检索" in tokens


def test_chunk_text_preserves_long_document_content() -> None:
    text = "第一段内容。" * 80
    chunks = chunk_text(text, max_length=120)

    assert len(chunks) > 1
    assert "".join(chunks) == text
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_retrieve_ranks_relevant_chunk_first() -> None:
    chunks = [
        StoredChunk("a:0", "a", "API", "FastAPI 使用 Pydantic 定义接口契约。"),
        StoredChunk("b:0", "b", "Music", "爵士乐通常包含即兴演奏。"),
    ]

    results = retrieve(chunks, "FastAPI 接口契约", 2)

    assert results[0].chunk.document_id == "a"


def test_answer_emits_citations_and_refuses_weak_evidence() -> None:
    chunks = [
        StoredChunk(
            "rag:0",
            "rag",
            "RAG",
            "可靠的 RAG 系统必须保存证据片段，并检查每个引用是否有效。",
        )
    ]

    supported = answer_question(chunks, "RAG 为什么需要引用？")
    unsupported = answer_question(chunks, "如何制作意大利面？")

    assert "【1】" in supported.answer
    assert supported.verification.status == "pass"
    assert "选择拒答" in unsupported.answer
    assert unsupported.citations == []


def test_vector_retrieval_can_match_without_shared_query_terms() -> None:
    chunks = [
        StoredChunk("api:0", "api", "API", "FastAPI 使用 Pydantic 定义接口契约。"),
        StoredChunk("music:0", "music", "Music", "爵士乐通常包含即兴演奏。"),
    ]

    results = retrieve_with_strategy(
        chunks,
        "web framework",
        2,
        mode="vector",
        embedding_provider=StubEmbeddingProvider(),
    )

    assert results[0].chunk.document_id == "api"
    assert results[0].vector_score == 1


def test_provider_failure_falls_back_with_observable_reason() -> None:
    class FailingProvider:
        name = "broken-semantic"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("not reached")

        def embed_query(self, text: str) -> list[float]:
            from app.providers import ProviderError

            raise ProviderError("model unavailable")

    response = answer_question(
        [
            StoredChunk(
                "rag:0",
                "rag",
                "RAG",
                "RAG 系统需要保留引用并检查证据覆盖。",
            )
        ],
        "RAG 为什么需要引用？",
        retrieval_mode="hybrid",
        embedding_provider=FailingProvider(),
    )

    assert response.metrics.retrieval_mode == "lexical-fallback"
    assert response.metrics.fallback_reasons == ["embedding_provider_error"]


def test_verifier_warns_when_a_fact_sentence_has_no_citation() -> None:
    citations = [
        CitationResponse(
            number=1,
            chunk_id="rag:0",
            document_id="rag",
            title="RAG",
            text="RAG 答案必须展示引用，方便用户回查原文。",
            score=1.0,
        )
    ]

    verification, coverage = verify_answer(
        "RAG 答案必须展示引用。【1】同时还需要人工复核。",
        citations,
        evidence_available=True,
    )

    assert verification.status == "warning"
    assert coverage == 0.5
